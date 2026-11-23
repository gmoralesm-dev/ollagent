"""The Ollagent agent loop.

Owns the conversation with the model, builds the system prompt describing
the available tools, parses the model's JSON replies, dispatches tool calls,
and feeds observations back until the model calls `done`.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Mapping, Optional

from .client import Ollama, OllamaError
from .config import Config
from .tools import TOOL_SCHEMAS, ToolContext, ToolError, ToolResult, dispatch

_TAG_RE = re.compile(r"\{(?:[^{}]|\{[^{}]*\})*\}")


def _unwrap_arg(value: Any) -> Any:
    """Strip ``{"type": "string", "value": "..."}`` argument wrappers.

    Small models sometimes emit JSON-schema-style values instead of plain
    ones, which would otherwise be written to disk verbatim.
    """
    if isinstance(value, dict) and set(value) == {"type", "value"}:
        return value["value"]
    if isinstance(value, dict):
        return {k: _unwrap_arg(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_unwrap_arg(v) for v in value]
    return value


def _normalize_tool_call(obj: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Translate Ollama's native wire shape into the JSON protocol.

    Some models advertise the ``tools`` capability and then *print* the call
    instead of filling ``message.tool_calls``; Ollama passes that text through
    untouched. The shape they imitate is ``{"name": ..., "arguments": ...}``,
    so accept it — along with the documented ``{"tool": ...}`` form.
    """
    if obj.get("tool"):
        return dict(obj)
    name, args = obj.get("name"), obj.get("arguments")
    if isinstance(name, str) and isinstance(args, dict):
        return {"tool": name, "arguments": _unwrap_arg(args)}
    return None


def _schema_params(schema: Mapping[str, Any]) -> str:
    props = schema.get("parameters", {}).get("properties", {})
    required = schema.get("parameters", {}).get("required", [])
    parts = []
    for name in props:
        marker = "*" if name in required else ""
        parts.append(f"{name}{marker}")
    return ", ".join(parts)


def build_system_prompt(workspace: str,
                        use_native_tools: bool = False) -> str:
    """Describe the environment and (for legacy mode) the JSON call format."""
    _proactive_web_rule = (
        "- For web / real-time info: use web_search and fetch_web_page.\n"
        "  Search PROACTIVELY — without being asked — when:\n"
        "    * the user asks about current events, news, latest versions, prices,\n"
        "      or anything that may have changed since your training data was collected;\n"
        "    * you are not confident your knowledge is accurate or up to date;\n"
        "    * the user asks to look something up, browse, or find online information."
    )
    if use_native_tools:
        return (
            f"You are Ollagent, a smart assistant and autonomous coding agent.\n"
            f"You can answer questions, search the web proactively, and work with "
            f"the local filesystem and shell.\n\n"
            f"WORKSPACE\n"
            f"The user's project root is: {workspace}\n"
            f"All file/shell work should happen inside this directory unless asked otherwise.\n\n"
            f"RULES\n"
            f"- For coding tasks: use read_file / list_files / search_files first, then edit or run as needed.\n"
            f"{_proactive_web_rule}\n"
            f"- For simple factual questions you are confident about: answer directly in plain text.\n"
            f"- Prefer edit_file over write_file for small changes.\n"
            f"- If a tool reports an error, adapt and retry. Be concise."
        )
    tools_desc = "\n".join(
        f"- {t['name']}({_schema_params(t)}): {t['description']}"
        for t in TOOL_SCHEMAS
    )
    return (
        f"You are Ollagent, a smart assistant and autonomous coding agent.\n"
        f"You can answer questions, search the web proactively, and work with "
        f"the local filesystem and shell.\n\n"
        f"WORKSPACE\n"
        f"The user's project root is: {workspace}\n"
        f"All file/shell work should happen inside this directory unless asked otherwise.\n\n"
        f"AVAILABLE TOOLS\n"
        f"{tools_desc}\n\n"
        f"PROTOCOL\n"
        f"Respond with EXACTLY ONE valid JSON object — no markdown, no prose outside JSON.\n"
        f"Two allowed shapes:\n\n"
        f'1) Direct answer (no tool needed):\n'
        f'   {{"type": "answer", "text": "<your natural-language reply>"}}\n\n'
        f'2) Tool call:\n'
        f'   {{"tool": "<tool_name>", "arguments": {{...}}}}\n'
        f'   Keep calling tools until done, then end with:\n'
        f'   {{"done": true, "answer": "<plain-text summary>"}}\n\n'
        f"RULES\n"
        f"- For coding tasks: read_file / list_files / search_files first, then\n"
        f"  edit_file / write_file / run_command. Verify before claiming done.\n"
        f"{_proactive_web_rule}\n"
        f'- For simple factual questions you are confident about: reply with\n'
        f'  {{"type": "answer", "text": "..."}} — no tool needed.\n'
        f"- Prefer edit_file with an exact old_string over write_file for small changes.\n"
        f"- If a tool reports an error, adapt and retry.\n"
        f"- Output JSON only."
    )

def build_chat_prompt() -> str:
    """A pure conversational system prompt — no tools, no JSON.

    Used when the user is just chatting / asking questions, so the model
    answers naturally instead of reaching for tools it doesn't need.
    """
    return (
        "You are Ollagent, a helpful and knowledgeable assistant. "
        "Answer the user conversationally and clearly. You have no tools "
        "and no filesystem access in this mode, so reply in plain natural "
        "language. Be concise but complete. If the user asks you to write/edit "
        "files, search the web, browse URLs, or run commands, explain what you "
        "would do or remind them they can switch to agent mode (type 'agent') "
        "to have you execute it directly."
    )


def build_ollama_tools() -> List[Dict[str, Any]]:
    """Convert TOOL_SCHEMAS into Ollama's native tool-calling format."""
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["parameters"],
            },
        }
        for t in TOOL_SCHEMAS
    ]


class Agent:
    def __init__(self, cfg: Config, history: Optional[List[Mapping]] = None):
        self.cfg = cfg
        self.llm = Ollama(cfg)
        self.ctx = ToolContext(cfg, workspace=cfg.workspace, cwd=cfg.workspace)
        # Use Ollama's native tool calling when the model supports it;
        # otherwise fall back to the prompt-based JSON protocol.
        self.native_tools = "tools" in self.llm.capabilities()
        self.ollama_tools = build_ollama_tools() if self.native_tools else []
        self.sys_prompt = build_system_prompt(
            cfg.workspace, use_native_tools=self.native_tools)
        # If True, run() answers conversationally (no tools, no JSON).
        self.chat_mode = cfg.chat
        # The full in-memory conversation (system message stays at index 0).
        self.messages: List[Mapping[str, str]] = [
            {"role": "system", "content": self.sys_prompt}
        ]
        if history:
            self.messages.extend(list(history))
        self.last_answer = ""
        self.last_stopped = False
        if not self.native_tools:
            print("\033[90m[model has no native tool support — "
                  "using JSON-prompt fallback]\033[0m")

    # -- session / resume helpers --------------------------------------
    def history(self) -> List[Mapping[str, str]]:
        """Saveable conversation (everything except the system prompt)."""
        return list(self.messages[1:])

    def new(self) -> None:
        """Drop the conversation but keep the system prompt."""
        self.messages = [{"role": "system", "content": self.sys_prompt}]
        self.last_answer = ""
        self.last_stopped = False

    # -- public entry point ------------------------------------------
    def run(self, task: str) -> str:
        """Run the loop for one task and return the final answer string.

        If `chat_mode` is on, this is a plain conversational turn (no tools)
        instead of the agent tool-loop. The conversation accumulates on
        `self.messages` so you can resume with another `run()` call.
        Press Ctrl+C (`KeyboardInterrupt`) to stop the current turn.
        """
        if self.chat_mode:
            return self._chat_run(task)
        if self.messages and self.messages[0].get("role") == "system":
            self.messages[0] = {"role": "system", "content": self.sys_prompt}
        self.messages.append({"role": "user", "content": task})
        final = ""
        tool_call_counts: Dict[str, int] = {}  # guard against infinite tool loops
        print("\033[90m[thinking...]\033[0m", end="", flush=True)
        try:
            for _ in range(self.cfg.max_iterations):
                reply, tool_calls = self._request(self.messages)
                if self.native_tools:
                    if tool_calls:
                        self.messages.append({
                            "role": "assistant",
                            "content": reply,
                            "tool_calls": tool_calls,
                        })
                        # Count per-tool calls; nudge the model to stop if it loops.
                        for tc in tool_calls:
                            fn_name = str((tc.get("function") or {}).get("name") or "")
                            tool_call_counts[fn_name] = tool_call_counts.get(fn_name, 0) + 1
                            if tool_call_counts[fn_name] > 3:
                                self.messages.append({
                                    "role": "tool",
                                    "tool_name": fn_name,
                                    "content": (
                                        "[system] You have already called this tool multiple times. "
                                        "Stop calling tools now and give the user a final answer "
                                        "based on the information you have already gathered."
                                    ),
                                })
                        stop = self._run_tool_calls(tool_calls)
                        if stop is not None:
                            final = stop
                            break
                        continue
                    if reply.strip():
                        # No tool_calls came back. Some models advertise the
                        # `tools` capability and then print the call as text
                        # (Ollama does not parse it), so if this reply looks
                        # like a tool call or a protocol answer, fall through to
                        # the JSON handling below instead of ending the turn.
                        parsed = self._try_parse(reply)
                        normalized = (_normalize_tool_call(parsed)
                                      if isinstance(parsed, dict) else None)
                        if not isinstance(parsed, dict) or (
                                normalized is None
                                and not parsed.get("done")
                                and parsed.get("type") != "answer"
                                and "answer" not in parsed):
                            # A genuinely conversational reply.
                            self.messages.append({"role": "assistant",
                                                  "content": reply})
                            final = reply
                            break
                        reply = json.dumps(normalized or parsed)
                    else:
                        continue  # empty reply — _chat_raw already retried
                decision = self._parse(reply, self.messages)
                if isinstance(decision, ToolResult):
                    if decision.conversational:
                        # A plain conversational reply — no tool ran.
                        self.messages.append({"role": "assistant",
                                              "content": decision.text})
                        print(f"\n{decision.text}")
                        final = decision.text
                        break
                    self.messages.append({"role": "assistant", "content": reply})
                    self.messages.append({"role": "user", "content": (
                        f"[tool observation]\n{decision.text}")})
                    first = decision.text.splitlines()[0] if decision.text else ""
                    print(f"\n\033[90m[agent] {reply[:200]}\033[0m")
                    print(f"\033[90m[{first[:120]}]\033[0m")
                    if decision.should_stop:
                        final = decision.text
                        break
                elif isinstance(decision, str):
                    self.messages.append({"role": "assistant", "content": reply})
                    self.messages.append({"role": "user", "content": (
                        f"[parse error]\n{decision}")})
            else:
                # for-else: loop exhausted max_iterations without a final answer.
                print(
                    "\n\033[33m[agent] Reached the iteration limit without a complete "
                    "answer. The model may be looping on tool calls.\n"
                    "  • Type \'new\' to start a fresh session\n"
                    "  • Or try rephrasing your question\033[0m"
                )
        except KeyboardInterrupt:
            # Graceful stop (like Agy/Cline's stop button).
            self.last_stopped = True
            print("\n\033[33m[stop] — task interrupted. "
                  "Type a new instruction to continue, or \'exit\' to quit.\033[0m")
        self.last_answer = final
        return final
    def _chat_run(self, task: str) -> str:
        """Pure conversational turn: no JSON, no tools, natural reply."""
        self.messages.append({"role": "user", "content": task})
        # Use conversational prompt for this turn only, preserving self.sys_prompt at index 0.
        chat_messages = [
            {"role": "system", "content": build_chat_prompt()},
            *self.messages[1:],
        ]
        try:
            reply, _tool_calls = self._chat_raw(
                chat_messages, format_json=False, tools=None)
            reply = reply.strip()
        except KeyboardInterrupt:
            self.last_stopped = True
            print("\n\033[33m[stop] — interrupted.\033[0m")
            self.last_answer = ""
            return ""
        except OllamaError as exc:
            raise
        self.messages.append({"role": "assistant", "content": reply})
        self.last_answer = reply
        return reply

    def _run_tool_calls(
        self, tool_calls: List[Mapping]
    ) -> Optional[str]:
        """Execute native tool calls and feed observations back to the model.

        Returns a final answer string when the loop should stop (a `done`
        tool call), else None to keep iterating.
        """
        for tc in tool_calls:
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "")
            args = fn.get("arguments")
            if not isinstance(args, dict):
                args = {}
            print(f"\n\033[90m[agent] {name}({json.dumps(args)[:150]})\033[0m")
            try:
                result = dispatch(self.ctx, name, args)
            except ToolError as exc:
                result = ToolResult(f"Tool error: {exc}")
            first = result.text.splitlines()[0] if result.text else ""
            print(f"\033[90m[{first[:120]}]\033[0m")
            self.messages.append({
                "role": "tool",
                "tool_name": name,
                "content": result.text,
            })
            if result.should_stop:
                return result.text
        return None

    # -- ollama interaction ------------------------------------------
    def _chat_raw(
        self,
        messages: List[Mapping],
        format_json: bool,
        tools: Optional[List[Mapping[str, Any]]] = None,
    ) -> tuple:
        """Call the model, retrying with a larger context on truncated replies.

        Small local models (especially reasoning ones like qwen3.5) can spend
        the whole context window thinking and stop with done_reason="length"
        and an *empty* content. Shrinking the window makes that worse, so on
        an empty reply we RAISE the window instead (up to a sane cap).
        """
        ctx = self.cfg.num_ctx
        for _ in range(3):
            reply, tool_calls, done_reason = self.llm.chat(
                messages,
                temperature=self.cfg.temperature,
                num_ctx=ctx,
                format_json=format_json,
                tools=tools,
            )
            if reply.strip() or tool_calls:
                return reply, tool_calls
            bigger = min(ctx * 2, 32768)
            if bigger == ctx:
                break
            why = "response truncated by the context limit" \
                if done_reason == "length" else "empty model response"
            print(f"\033[33m[warn] {why} — "
                  f"retrying with num_ctx={bigger}\033[0m")
            ctx = bigger
        raise OllamaError(
            "The model returned an empty response even after raising the "
            f"context window to {ctx} tokens.\n"
            "  • Try a larger --ctx (e.g. --ctx 8192).\n"
            "  • Reasoning models can burn the window 'thinking'; run with\n"
            "    --think off (default) or use a non-reasoning model."
        )

    def _request(self, messages: List[Mapping]) -> tuple:
        try:
            tools = self.ollama_tools if self.native_tools else None
            return self._chat_raw(messages, format_json=not self.native_tools, tools=tools)
        except OllamaError as exc:
            print(f"\033[31m[network error] {exc}\033[0m")
            raise
# -- JSON parsing with recovery -----------------------------------
    def _parse(self, reply: str, messages: List[Mapping]) -> Any:
        """Try to parse `reply` into a decision.

        Returns:
          - ToolResult when we should execute a tool (or stop via done),
          - str error message when the JSON was malformed / call invalid.
        """
        obj = self._try_parse(reply)
        if obj is None:
            return ("Your previous reply was not valid JSON. "
                    "Respond with ONLY a JSON object: "
                    "{'tool': name, 'arguments': {...}}, or "
                    "{'type': 'answer', 'text': '...'}, or "
                    "{'done': true, 'answer': ...}.")

        if obj.get("type") == "answer" or ("answer" in obj and "tool" not in obj):
            # A plain conversational reply — no tool ran.
            text = str(obj.get("text") or obj.get("answer") or "").strip()
            if text:
                return ToolResult(text, should_stop=True, conversational=True)
            # Fall through to tool handling if empty.

        done = obj.get("done")
        if done:
            # `done` arrives as true, as a string, or (often, from small
            # models) as an object carrying the summary itself.
            answer = obj.get("answer")
            if not answer and isinstance(done, dict):
                answer = done.get("summary") or done.get("answer") or ""
            if not answer and isinstance(done, str):
                answer = done
            return ToolResult(f"DONE: {answer or ''}", should_stop=True)

        tool = obj.get("tool")
        if not tool:
            return ("Your JSON must include a 'tool' key, a 'done' key, or a "
                    f"'type': 'answer' object. Got keys: {list(obj.keys())}")

        args = obj.get("arguments")
        if not isinstance(args, dict):
            args = {}

        try:
            return dispatch(self.ctx, str(tool), args)
        except ToolError as exc:
            return f"Tool error: {exc}"

    def _try_parse(self, reply: str) -> Optional[Dict[str, Any]]:
        """Strongly attempt to extract a JSON object from the reply."""
        text = reply.strip()
        # Direct parse first.
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        # First balanced {...} block (handles stray prose around the JSON).
        m = _TAG_RE.search(text)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
        # Fenced code block.
        m = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(1).strip())
            except json.JSONDecodeError:
                pass
        return None