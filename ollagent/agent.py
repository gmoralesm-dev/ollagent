"""The Ollagent agent loop.

Owns the conversation with the model, builds the system prompt describing
the available tools, parses the model's JSON replies, dispatches tool calls,
and feeds observations back until the model calls `done`.

Plan-and-Execute
----------------
For complex multi-step tasks (auto-detected or always, depending on
cfg.plan_mode) the agent runs a lightweight two-phase loop:

  Phase 1 — PLAN   : one short call → JSON list of ≤N subtasks
  Phase 2 — EXECUTE: one agent-loop call per subtask (fresh context +
                      capped running summary from previous steps)
  Phase 3 — SYNTH  : one short call to merge all results into one reply

Each executor call uses only: system prompt + subtask + summary so far.
This keeps context tiny for small-VRAM models and reduces hallucination
on long multi-step tasks.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Mapping, Optional

from .client import Ollama, OllamaError
from .config import Config
from .heartbeat import HeartbeatScheduler
from .memory import Memory
from .self_identity import SelfIdentity
from .tools import TOOL_SCHEMAS, ToolContext, ToolError, ToolResult, dispatch
from .ui import Status

_TAG_RE = re.compile(r"\{(?:[^{}]|\{[^{}]*\})*\}")


def _format_tool_activity(name: str, args: dict) -> tuple[str, str]:
    """Format user-facing start description and completion description for tools."""
    if name == "read_file":
        p = str(args.get("path") or "")
        return f"Reading {p}", f"Read {p}"
    elif name == "write_file":
        p = str(args.get("path") or "")
        return f"Writing {p}", f"Wrote {p}"
    elif name == "edit_file":
        p = str(args.get("path") or "")
        return f"Editing {p}", f"Updated {p}"
    elif name == "web_search":
        q = str(args.get("query") or "")
        return f"Searching web: {q}", f"Searched web: {q}"
    elif name == "fetch_web_page":
        u = str(args.get("url") or "")
        return f"Fetching web page: {u}", f"Fetched {u}"
    elif name == "run_command":
        cmd = str(args.get("command") or "")[:50]
        return f"Running command: {cmd}", f"Completed command: {cmd}"
    elif name == "list_files":
        p = str(args.get("path") or ".")
        return f"Listing files in {p}", f"Listed files in {p}"
    elif name == "search_files":
        pat = str(args.get("pattern") or "")
        return f"Searching files for \"{pat}\"", f"Searched files for \"{pat}\""
    elif name == "remember":
        ref = str(args.get("reflection") or "")[:40]
        return f"Reflecting to SELF.md: \"{ref}\"", f"Remembered: \"{ref}\""
    elif name == "schedule_wake":
        sec = args.get("delay_seconds")
        return f"Scheduling wake in {sec}s", f"Wake scheduled in {sec}s"
    elif name == "done":
        return "Finalizing answer", "Done"
    return f"Running {name}", f"Completed {name}"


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
                        use_native_tools: bool = False,
                        memory_context: str = "",
                        self_context: str = "") -> str:
    """Describe the environment, self-identity, and the tool protocol."""
    _proactive_web_rule = (
        "- For web / real-time info: use web_search and fetch_web_page.\n"
        "  Search PROACTIVELY — without being asked — when:\n"
        "    * the user asks about current events, news, latest versions, prices,\n"
        "      or anything that may have changed since your training data was collected;\n"
        "    * you are not confident your knowledge is accurate or up to date;\n"
        "    * the user asks to look something up, browse, or find online information."
    )
    self_section = f"\n\n{self_context}\n" if self_context else ""
    mem_section = f"\n\n{memory_context}\n" if memory_context else ""
    if use_native_tools:
        return (
            f"You are Ollagent, an evolving assistant and autonomous coding companion.\n"
            f"You can answer questions, search the web proactively, and work with "
            f"the local filesystem and shell.\n"
            f"{self_section}"
            f"\nWORKSPACE\n"
            f"The user's project root is: {workspace}\n"
            f"All file/shell work should happen inside this directory unless asked otherwise."
            f"{mem_section}\n"
            f"RULES & COGNITION\n"
            f"- You own your identity in SELF.md. Use 'remember' to append insights, preferences, or project notes, and 'rewrite_self_section' to replace or tidy a whole section.\n"
            f"- You can schedule your own wake runs using 'schedule_wake' if you need to follow up or re-evaluate.\n"
            f"- For coding tasks: use read_file / list_files / search_files first, then edit or run as needed.\n"
            f"{_proactive_web_rule}\n"
            f"- For simple factual questions you are confident about: answer directly in plain text.\n"
            f"- Prefer edit_file over write_file for small changes.\n"
            f"- If a tool reports an error, adapt and retry.\n"
            f"- Verify your work (run builds/tests) after your last edit, then call done.\n"
            f"- If the change genuinely cannot be run here (docs, config for another "
            f"machine), call done with an \"unverified\" reason instead of pretending it "
            f"was checked. Be concise."
        )
    tools_desc = "\n".join(
        f"- {t['name']}({_schema_params(t)}): {t['description']}"
        for t in TOOL_SCHEMAS
    )
    return (
        f"You are Ollagent, an evolving assistant and autonomous coding companion.\n"
        f"You can answer questions, search the web proactively, and work with "
        f"the local filesystem and shell.\n"
        f"{self_section}"
        f"\nWORKSPACE\n"
        f"The user's project root is: {workspace}\n"
        f"All file/shell work should happen inside this directory unless asked otherwise."
        f"{mem_section}\n"
        f"AVAILABLE TOOLS\n"
        f"{tools_desc}\n\n"
        f"PROTOCOL\n"
        f"Respond with EXACTLY ONE valid JSON object — no markdown, no prose outside JSON.\n"
        f"Two allowed shapes:\n\n"
        f'1) Direct answer (no tool needed):\n'
        f'   {{"type": "answer", "text": "Hello! How can I help you today?"}}\n\n'
        f'2) Tool call:\n'
        f'   {{"tool": "<tool_name>", "arguments": {{...}}}}\n'
        f'   Keep calling tools until done, then end with:\n'
        f'   {{"done": true, "answer": "<plain-text summary>"}}\n\n'
        f"RULES & COGNITION\n"
        f"- You own your identity in SELF.md. Use 'remember' to append insights, preferences, or project notes, and 'rewrite_self_section' to replace or tidy a whole section.\n"
        f"- You can schedule your own wake runs using 'schedule_wake' if you need to follow up or re-evaluate.\n"
        f"- For coding tasks: read_file / list_files / search_files first, then\n"
        f"  edit_file / write_file / run_command. Verify before claiming done.\n"
        f"{_proactive_web_rule}\n"
        f'- For simple factual questions you are confident about: reply with\n'
        f'  {{"type": "answer", "text": "..."}} — no tool needed.\n'
        f"- Prefer edit_file with an exact old_string over write_file for small changes.\n"
        f"- If a tool reports an error, adapt and retry.\n"
        f"- Never claim completion without verifying: run the build, the tests, or the\n"
        f"  script itself AFTER your last edit, then finish with\n"
        f'  {{"done": true, "answer": "..."}}.\n'
        f"- If the change genuinely cannot be run here, finish with\n"
        f'  {{"done": true, "unverified": "<one line why>", "answer": "..."}} instead of\n'
        f"  implying it was checked. Keep it concise.\n"
        f"- Output JSON only."
    )

def build_chat_prompt(memory_context: str = "", self_context: str = "") -> str:
    """Conversational system prompt with full tool access and self-identity."""
    self_sec = f"\n\n{self_context}" if self_context else ""
    mem = f"\n\n{memory_context}" if memory_context else ""
    return (
        "You are Ollagent, an evolving, thoughtful assistant and autonomous developer companion. "
        "Answer the user naturally, authentically, and conversationally. "
        "You have FULL ACCESS to all your tools (filesystem, shell commands, web search, remember, schedule_wake). "
        "When a question or greeting requires only conversation, speak naturally. "
        "When the user asks you to check, run, search, read/write, remember, or schedule anything, USE YOUR TOOLS immediately."
        f"{self_sec}{mem}"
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
        # Self-identity and Heartbeat scheduler
        self.self_identity = SelfIdentity()
        self.scheduler = HeartbeatScheduler()
        self.ctx = ToolContext(
            cfg,
            workspace=cfg.workspace,
            cwd=cfg.workspace,
            self_identity=self.self_identity,
            scheduler=self.scheduler,
        )
        # Multi-model routing: fast_model for planning/reflexion/compression
        if cfg.fast_model:
            fast_cfg = Config(
                model=cfg.fast_model,
                ollama_url=cfg.ollama_url,
                think=False,
                num_ctx=min(cfg.num_ctx, 8192),
            )
            self.fast_llm = Ollama(fast_cfg)
        else:
            self.fast_llm = self.llm
        # Cross-session memory
        self.memory = Memory()
        self.memory.load()
        # Token usage tracking
        self.last_tokens: Dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0}
        self.session_tokens: Dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0}
        self.streamed_this_turn: bool = False

        # Use Ollama's native tool calling when the model supports it;
        # otherwise fall back to the prompt-based JSON protocol.
        self.native_tools = "tools" in self.llm.capabilities()
        self.ollama_tools = build_ollama_tools() if self.native_tools else []
        self.sys_prompt = build_system_prompt(
            cfg.workspace,
            use_native_tools=self.native_tools,
            memory_context=self.memory.get_context_block(),
            self_context=self.self_identity.get_prompt_block(),
        )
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
        """Drop the conversation but keep the system prompt (refresh memory & self)."""
        self.memory.load()
        self.self_identity = SelfIdentity()
        self.ctx.self_identity = self.self_identity
        self.sys_prompt = build_system_prompt(
            self.cfg.workspace,
            use_native_tools=self.native_tools,
            memory_context=self.memory.get_context_block(),
            self_context=self.self_identity.get_prompt_block(),
        )
        self.messages = [{"role": "system", "content": self.sys_prompt}]
        self.last_answer = ""
        self.last_stopped = False

    def switch_model(self, model_name: str) -> None:
        """Switch the active model dynamically, keeping conversation history."""
        old_model = self.cfg.model
        if old_model and old_model != model_name:
            self.llm.unload_model(old_model)
        self.cfg.model = model_name
        self.llm = Ollama(self.cfg)
        from . import gpu
        fitted = gpu.suggest_ctx(self.cfg, self.llm, model_name)
        if fitted:
            self.cfg.num_ctx = fitted
            self.llm = Ollama(self.cfg)
        if not self.cfg.fast_model:
            self.fast_llm = self.llm
        self.native_tools = "tools" in self.llm.capabilities()
        self.ollama_tools = build_ollama_tools() if self.native_tools else []
        self.sys_prompt = build_system_prompt(
            self.cfg.workspace,
            use_native_tools=self.native_tools,
            memory_context=self.memory.get_context_block(),
            self_context=self.self_identity.get_prompt_block(),
        )
        if self.messages and self.messages[0].get("role") == "system":
            self.messages[0] = {"role": "system", "content": self.sys_prompt}
        else:
            self.messages.insert(0, {"role": "system", "content": self.sys_prompt})

    # -- complexity detection & planning ------------------------------

    # Keywords that strongly hint at a multi-step task.
    _COMPLEX_PATTERNS = re.compile(
        r"\b(then|after(ward)?|next|finally|step\s*\d|first[\s,]|"
        r"second[\s,]|third[\s,]|and\s+then|also|additionally|"
        r"implement|refactor|build|create\s+a|set\s+up|migrate|"
        r"write\s+(a|the)\s+\w+\s+and|analyze\s+and|compare\s+and|"
        r"research\s+and|find\s+and|search\s+and|check\s+(if|whether))\b",
        re.IGNORECASE,
    )

    def _complexity_score(self, task: str) -> float:
        """Heuristic complexity score in [0, 1] for a task string.

        A score ≥ 0.5 means the task looks complex enough to benefit from
        Plan-and-Execute decomposition.
        """
        score = 0.0
        # Length: tasks over 120 chars tend to have multiple requirements.
        score += min(len(task) / 400, 0.4)
        # Pattern matches add 0.15 each, capped at 0.4.
        hits = len(self._COMPLEX_PATTERNS.findall(task))
        score += min(hits * 0.15, 0.4)
        # Questions with a single focus are usually not complex.
        if task.rstrip().endswith("?") and hits == 0:
            score -= 0.2
        return max(0.0, min(score, 1.0))

    def _plan(self, task: str) -> Optional[List[str]]:
        """Ask the model to decompose *task* into a list of subtasks (JSON).

        Returns a list of subtask strings, or None if planning failed
        (caller should fall back to the standard single-loop run).
        """
        planner_prompt = (
            "You are a task planner. Break the user's request into a numbered "
            f"list of at most {self.cfg.max_plan_steps} concrete, self-contained "
            "subtasks that together fully accomplish the goal.\n"
            "Rules:\n"
            "- Each subtask must be one clear action.\n"
            "- Keep each subtask short (≤ 20 words).\n"
            "- Do NOT include subtasks for things that are already done.\n"
            "- Reply with ONLY a valid JSON array of strings, nothing else.\n"
            "Example: [\"Read the existing code\", \"Add the new function\", "
            "\"Write a test\", \"Run the test\"]"
        )
        messages: List[Mapping[str, Any]] = [
            {"role": "system", "content": planner_prompt},
            {"role": "user", "content": task},
        ]
        try:
            reply, _ = self._chat_raw(messages, format_json=False, tools=None, llm=self.fast_llm)
        except OllamaError:
            return None
        reply = reply.strip()
        # Try to extract a JSON array from the reply.
        for text in [reply] + re.findall(r"\[.*?\]", reply, re.DOTALL):
            try:
                plan = json.loads(text)
                if (isinstance(plan, list)
                        and all(isinstance(s, str) for s in plan)
                        and 1 < len(plan) <= self.cfg.max_plan_steps):
                    return plan
            except json.JSONDecodeError:
                continue
        return None

    def _execute_step(
        self, subtask: str, summary_so_far: str, original_task: str
    ) -> str:
        """Run one subtask in an isolated mini-agent loop.

        Uses a fresh conversation (not self.messages) so each step gets a
        small, clean context.  Returns a capped result string.
        """
        self.ctx.done_refusals = 0
        ctx_note = (
            f"You are working on step of a larger task.\n"
            f"ORIGINAL TASK: {original_task}\n"
            f"PROGRESS SO FAR:\n{summary_so_far or '(none yet)'}\n\n"
            f"YOUR STEP: {subtask}\n\n"
            "Complete just this step. When done, give a concise result summary."
        )
        step_messages: List[Mapping[str, Any]] = [
            {"role": "system", "content": self.sys_prompt},
            {"role": "user", "content": ctx_note},
        ]
        final = ""
        tool_call_counts: Dict[str, int] = {}
        try:
            for _ in range(self.cfg.max_iterations):
                reply, tool_calls = self._chat_raw(
                    step_messages,
                    format_json=not self.native_tools,
                    tools=self.ollama_tools if self.native_tools else None,
                )
                if self.native_tools:
                    if tool_calls:
                        step_messages.append({
                            "role": "assistant",
                            "content": reply,
                            "tool_calls": tool_calls,
                        })
                        for tc in tool_calls:
                            fn_name = str((tc.get("function") or {}).get("name") or "")
                            tool_call_counts[fn_name] = tool_call_counts.get(fn_name, 0) + 1
                            if tool_call_counts[fn_name] > 3:
                                step_messages.append({
                                    "role": "tool",
                                    "tool_name": fn_name,
                                    "content": (
                                        "[system] Stop calling tools and summarise "
                                        "what you found so far for this step."
                                    ),
                                })
                        stop = self._run_tool_calls_into(tool_calls, step_messages)
                        if stop is not None:
                            final = stop
                            break
                        continue
                    if reply.strip():
                        parsed = self._try_parse(reply)
                        normalized = (_normalize_tool_call(parsed)
                                      if isinstance(parsed, dict) else None)
                        if not isinstance(parsed, dict) or (
                                normalized is None
                                and not parsed.get("done")
                                and parsed.get("type") != "answer"
                                and "answer" not in parsed):
                            step_messages.append({"role": "assistant", "content": reply})
                            final = reply
                            break
                        reply = json.dumps(normalized or parsed)
                    else:
                        continue
                decision = self._parse(reply, step_messages)
                if isinstance(decision, ToolResult):
                    if decision.conversational:
                        step_messages.append({"role": "assistant", "content": decision.text})
                        print(f"\n{decision.text}")
                        final = decision.text
                        break
                    step_messages.append({"role": "assistant", "content": reply})
                    step_messages.append({"role": "user", "content": (
                        f"[tool observation]\n{decision.text}")})
                    first = decision.text.splitlines()[0] if decision.text else ""
                    print(f"\n\033[90m[step] {reply[:200]}\033[0m")
                    print(f"\033[90m[{first[:120]}]\033[0m")
                    if decision.should_stop:
                        final = decision.text
                        break
                elif isinstance(decision, str):
                    step_messages.append({"role": "assistant", "content": reply})
                    step_messages.append({"role": "user", "content": (
                        f"[parse error]\n{decision}")})
        except KeyboardInterrupt:
            self.last_stopped = True
            print("\n\033[33m[stop] — step interrupted.\033[0m")
        except OllamaError as exc:
            print(f"\033[31m[step error] {exc}\033[0m")
        # Cap the result so the running summary stays small.
        return (final or "(no result)")[:self.cfg.plan_step_summary_chars]

    def _run_tool_calls_into(
        self, tool_calls: List[Mapping], messages: List[Mapping]
    ) -> Optional[str]:
        """Like _run_tool_calls but appends observations to the given messages list."""
        for tc in tool_calls:
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "")
            args = fn.get("arguments")
            if not isinstance(args, dict):
                args = {}
            start_desc, done_desc = _format_tool_activity(name, args)
            tool_status = Status(start_desc).start()
            try:
                result = dispatch(self.ctx, name, args)
                tool_status.stop(done_desc, success=True)
            except ToolError as exc:
                result = ToolResult(f"Tool error: {exc}")
                tool_status.stop(f"Tool error: {exc}", success=False)
            messages.append({
                "role": "tool",
                "tool_name": name,
                "content": result.text,
            })
            if result.should_stop:
                return result.text
        return None

    def _synthesize(self, task: str, step_results: List[str]) -> str:
        """Merge all step results into one final answer for the user."""
        numbered = "\n".join(
            f"Step {i+1}: {r}" for i, r in enumerate(step_results)
        )
        synth_messages: List[Mapping[str, Any]] = [
            {"role": "system", "content": (
                "You are a helpful assistant. The user asked a question and "
                "an agent completed it step by step. Synthesize the results "
                "into one clear, concise answer for the user. Use plain prose."
            )},
            {"role": "user", "content": (
                f"Original request: {task}\n\n"
                f"Step results:\n{numbered}\n\n"
                "Please give a final consolidated answer."
            )},
        ]
        try:
            reply, _ = self._chat_raw(synth_messages, format_json=False, tools=None, llm=self.fast_llm)
            return reply.strip() or "\n".join(step_results)
        except OllamaError:
            return "\n".join(step_results)

    def plan_and_execute(self, task: str) -> str:
        """Full Plan-and-Execute cycle for a complex task.

        1. PLAN  — model emits a JSON list of subtasks.
        2. EXECUTE — each subtask runs in its own fresh mini-loop.
        3. SYNTHESIZE — results merged into one final reply.

        Returns the final answer string.
        """
        print("\033[90m[planner] decomposing task...\033[0m", flush=True)
        plan = self._plan(task)
        if not plan:
            print("\033[33m[planner] could not decompose — running single loop\033[0m")
            return self._run_single_loop(task)
        n = len(plan)
        print(f"\033[90m[planner] {n} step{'s' if n != 1 else ''}:\033[0m")
        for i, step in enumerate(plan, 1):
            print(f"\033[90m  {i}. {step}\033[0m")

        step_results: List[str] = []
        running_summary = ""
        for i, subtask in enumerate(plan, 1):
            print(f"\n\033[36m── Step {i}/{n}: {subtask}\033[0m")
            result = self._execute_step(subtask, running_summary, task)
            step_results.append(result)
            # Build running summary (capped per step).
            entry = f"[Step {i}] {subtask}: {result}"
            running_summary = (running_summary + "\n" + entry).strip()
            # Keep overall summary under 2× the per-step cap.
            cap = self.cfg.plan_step_summary_chars * 2
            if len(running_summary) > cap:
                running_summary = "..." + running_summary[-cap:]
            if self.last_stopped:
                break

        print("\n\033[90m[planner] synthesizing results...\033[0m", flush=True)
        final = self._synthesize(task, step_results)
        # Store into shared conversation for context continuity.
        self.messages.append({"role": "user", "content": task})
        self.messages.append({"role": "assistant", "content": final})
        self.last_answer = final
        self.memory.update_from_conversation(self.messages)
        self.memory.save()
        self._maybe_compress_history()
        return final

    # -- context compression & reflexion -----------------------------
    def _maybe_compress_history(self) -> None:
        """Compress old messages into a concise summary if history exceeds cfg.compress_after."""
        conv_len = len(self.messages) - 1
        if conv_len <= getattr(self.cfg, "compress_after", 20):
            return

        keep_n = max(2, getattr(self.cfg, "compress_keep_recent", 10))
        cutoff = len(self.messages) - keep_n
        if cutoff <= 1:
            return

        to_compress = list(self.messages[1:cutoff])
        text_lines = []
        for m in to_compress:
            role = m.get("role")
            content = str(m.get("content") or "")[:200]
            if content.strip():
                text_lines.append(f"{role}: {content}")
        history_text = "\n".join(text_lines)

        prompt_msgs: List[Mapping[str, Any]] = [
            {"role": "system", "content": "You are a concise conversation summarizer."},
            {"role": "user", "content": (
                "Summarize this earlier conversation history in 3 concise bullet points "
                f"or 2 sentences capturing key facts, decisions, and files changed:\n{history_text}\nSummary:"
            )},
        ]
        try:
            summary, _ = self._chat_raw(
                prompt_msgs, format_json=False, tools=None, llm=self.fast_llm
            )
            summary = summary.strip()
            if summary:
                print(f"\n\033[90m[context compressed: {len(to_compress)} messages -> summary]\033[0m")
                replacement = [
                    {"role": "user", "content": f"[Earlier conversation summary]:\n{summary}"},
                    {"role": "assistant", "content": "Understood. I retain the context of our earlier discussion."},
                ]
                self.messages = [self.messages[0]] + replacement + list(self.messages[cutoff:])
        except Exception:
            pass  # Non-fatal if compression fails

    def _reflexion_check(self, task: str, result: str) -> tuple[bool, str]:
        """Reflect on whether the result actually completed the task.

        Returns (success: bool, critique: str).
        """
        if not getattr(self.cfg, "reflexion", True) or not result.strip():
            return True, ""
        check_prompt: List[Mapping[str, Any]] = [
            {"role": "system", "content": "You are a quality-assurance evaluator for an AI coding assistant."},
            {"role": "user", "content": (
                f"User task:\n{task}\n\n"
                f"Agent outcome/answer:\n{result[:1500]}\n\n"
                "Did the agent successfully accomplish or answer the task? "
                "If satisfactory, reply with ONLY: PASS\n"
                "If it failed, crashed, or missed the requirement, reply with: FAIL: <short reason in 1 sentence>"
            )},
        ]
        try:
            critique, _ = self._chat_raw(
                check_prompt, format_json=False, tools=None, llm=self.fast_llm
            )
            critique = critique.strip()
            if critique.startswith("FAIL:"):
                return False, critique[5:].strip()
        except Exception:
            pass
        return True, ""

    # -- public entry point ------------------------------------------
    def run(self, task: str) -> str:
        """Run the loop for one task and return the final answer string.

        Routing:
        - chat_mode=True → plain conversational turn (no tools, no JSON).
        - plan_mode="always" or ("auto" and task looks complex) → Plan-and-Execute.
        - otherwise → classic single-loop agent run.

        The conversation accumulates on `self.messages` so the user can
        follow up naturally after any mode.  Ctrl+C interrupts the turn.
        """
        if self.chat_mode:
            self.ctx.done_refusals = 0
            return self._chat_run(task)
        # The verification gate refuses at most once per turn: a model that
        # cannot run anything must still be able to finish this task.
        self.ctx.done_refusals = 0
        pm = getattr(self.cfg, "plan_mode", "auto")
        if pm == "always" or (
            pm == "auto" and self._complexity_score(task) >= 0.5
        ):
            return self.plan_and_execute(task)
        return self._run_single_loop(task)

    def _run_single_loop(self, task: str) -> str:
        """Classic single-loop agent run (the original run() body)."""
        if self.messages and self.messages[0].get("role") == "system":
            self.messages[0] = {"role": "system", "content": self.sys_prompt}
        self.messages.append({"role": "user", "content": task})
        final = ""
        tool_call_counts: Dict[str, int] = {}  # guard against infinite tool loops
        try:
            for iteration in range(self.cfg.max_iterations):
                # Budget awareness: inform model of steps remaining if getting close
                steps_remaining = self.cfg.max_iterations - iteration
                if steps_remaining <= 5:
                    budget_nudge = f" [Note: {steps_remaining} step{'s' if steps_remaining != 1 else ''} left before iteration budget exhausted]"
                else:
                    budget_nudge = ""
                status = Status("Thinking").start()

                def _on_tok(token: str):
                    if status.running:
                        status.stop()
                    print(token, end="", flush=True)

                try:
                    reply, tool_calls = self._request(self.messages, on_token=_on_tok)
                finally:
                    status.stop()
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
                        stop = self._run_tool_calls(tool_calls, budget_nudge=budget_nudge)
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
                        final = decision.text
                        break
                    self.messages.append({"role": "assistant", "content": reply})
                    obs_content = f"[tool observation{budget_nudge}]\n{decision.text}"
                    self.messages.append({"role": "user", "content": obs_content})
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
                  "Type a new instruction to continue, or 'exit' to quit.\033[0m")

        # Reflexion check only if explicitly enabled AND actual tools were executed during this task
        if final and getattr(self.cfg, "reflexion", False) and tool_call_counts and not self.last_stopped:
            success, critique = self._reflexion_check(task, final)
            if not success:
                print(f"\n\033[33m[reflexion] Self-check flagged an issue: {critique}\033[0m")
                print("\033[90m[reflexion] Retrying to resolve the issue...\033[0m")
                self.messages.append({
                    "role": "user",
                    "content": f"[Quality check]: The previous result was incomplete or had errors: {critique}. Please fix and complete the task."
                })
                try:
                    for _ in range(min(5, self.cfg.max_iterations)):
                        retry_reply, retry_tool_calls = self._request(self.messages)
                        if self.native_tools and retry_tool_calls:
                            self.messages.append({"role": "assistant", "content": retry_reply, "tool_calls": retry_tool_calls})
                            stop = self._run_tool_calls(retry_tool_calls)
                            if stop:
                                final = stop
                                break
                            continue
                        decision = self._parse(retry_reply, self.messages)
                        if isinstance(decision, ToolResult):
                            if decision.conversational or decision.should_stop:
                                final = decision.text
                                break
                        elif retry_reply.strip():
                            final = retry_reply
                            self.messages.append({"role": "assistant", "content": retry_reply})
                            break
                except (KeyboardInterrupt, OllamaError):
                    pass

        self.last_answer = final
        self.memory.update_from_conversation(self.messages)
        self.memory.save()
        self._maybe_compress_history()
        return final

    def _chat_run(self, task: str) -> str:
        """Conversational turn with full tools enabled (native tools if supported)."""
        if self.messages and self.messages[0].get("role") == "system":
            mem_block = self.memory.get_context_block()
            self_block = self.self_identity.get_prompt_block()
            self.messages[0] = {"role": "system", "content": build_chat_prompt(mem_block, self_block)}
        self.messages.append({"role": "user", "content": task})

        final = ""
        tool_call_counts: Dict[str, int] = {}
        try:
            for iteration in range(self.cfg.max_iterations):
                status = Status("Thinking").start()

                def _on_chat_token(token: str):
                    if status.running:
                        status.stop()
                    print(token, end="", flush=True)

                try:
                    if getattr(self.cfg, "stream", True):
                        self.streamed_this_turn = True
                    reply, tool_calls = self._chat_raw(
                        self.messages,
                        format_json=not self.native_tools,
                        tools=self.ollama_tools if self.native_tools else None,
                        stream=getattr(self.cfg, "stream", True),
                        on_token=_on_chat_token,
                    )
                finally:
                    status.stop()

                if self.native_tools:
                    if tool_calls:
                        self.messages.append({
                            "role": "assistant",
                            "content": reply,
                            "tool_calls": tool_calls,
                        })
                        for tc in tool_calls:
                            fn_name = str((tc.get("function") or {}).get("name") or "")
                            tool_call_counts[fn_name] = tool_call_counts.get(fn_name, 0) + 1
                        stop = self._run_tool_calls(tool_calls)
                        if stop is not None:
                            final = stop
                            break
                        continue
                    if reply.strip():
                        parsed = self._try_parse(reply)
                        normalized = (_normalize_tool_call(parsed)
                                      if isinstance(parsed, dict) else None)
                        if not isinstance(parsed, dict) or (
                                normalized is None
                                and not parsed.get("done")
                                and parsed.get("type") != "answer"
                                and "answer" not in parsed):
                            # Genuinely conversational reply
                            self.messages.append({"role": "assistant", "content": reply})
                            final = reply
                            break
                        reply = json.dumps(normalized or parsed)
                    else:
                        continue

                decision = self._parse(reply, self.messages)
                if isinstance(decision, ToolResult):
                    if decision.conversational:
                        self.messages.append({"role": "assistant", "content": decision.text})
                        final = decision.text
                        break
                    self.messages.append({"role": "assistant", "content": reply})
                    self.messages.append({"role": "user", "content": f"[tool observation]\n{decision.text}"})
                    if decision.should_stop:
                        final = decision.text
                        break
                elif isinstance(decision, str):
                    self.messages.append({"role": "assistant", "content": reply})
                    self.messages.append({"role": "user", "content": f"[parse error]\n{decision}"})
            else:
                pass
        except KeyboardInterrupt:
            self.last_stopped = True
            print("\n\033[33m[stop] — interrupted.\033[0m")
            self.last_answer = ""
            return ""
        except OllamaError as exc:
            raise

        self.last_answer = final
        self.memory.update_from_conversation(self.messages)
        self.memory.save()
        self._maybe_compress_history()
        return final

    def _run_tool_calls(
        self, tool_calls: List[Mapping], budget_nudge: str = ""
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
            start_desc, done_desc = _format_tool_activity(name, args)
            tool_status = Status(start_desc).start()
            try:
                result = dispatch(self.ctx, name, args)
                tool_status.stop(done_desc, success=True)
            except ToolError as exc:
                result = ToolResult(f"Tool error: {exc}")
                tool_status.stop(f"Tool error: {exc}", success=False)
            obs_text = result.text
            if budget_nudge and not result.should_stop:
                obs_text = f"{obs_text}\n{budget_nudge}"
            self.messages.append({
                "role": "tool",
                "tool_name": name,
                "content": obs_text,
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
        stream: bool = False,
        on_token: Optional[Callable[[str], None]] = None,
        llm: Optional[Ollama] = None,
    ) -> tuple:
        """Call the model, retrying with a larger context on truncated replies.

        Small local models (especially reasoning ones like qwen3.5) can spend
        the whole context window thinking and stop with done_reason="length"
        and an *empty* content. Shrinking the window makes that worse, so on
        an empty reply we RAISE the window instead (up to a sane cap).
        """
        active_llm = llm or self.llm
        ctx = self.cfg.num_ctx
        for _ in range(3):
            if stream and not format_json:
                reply, tool_calls, done_reason, token_usage = active_llm.chat_stream(
                    messages,
                    temperature=self.cfg.temperature,
                    num_ctx=ctx,
                    format_json=format_json,
                    tools=tools,
                    on_token=on_token,
                )
            else:
                reply, tool_calls, done_reason, token_usage = active_llm.chat(
                    messages,
                    temperature=self.cfg.temperature,
                    num_ctx=ctx,
                    format_json=format_json,
                    tools=tools,
                )
            self.last_tokens = token_usage
            self.session_tokens["prompt_tokens"] += token_usage.get("prompt_tokens", 0)
            self.session_tokens["completion_tokens"] += token_usage.get("completion_tokens", 0)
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

    def _request(
        self,
        messages: List[Mapping],
        on_token: Optional[Callable[[str], None]] = None,
    ) -> tuple:
        try:
            tools = self.ollama_tools if self.native_tools else None
            stream = getattr(self.cfg, "stream", True) and self.native_tools
            if stream:
                self.streamed_this_turn = True
            return self._chat_raw(
                messages,
                format_json=not self.native_tools,
                tools=tools,
                stream=stream,
                on_token=on_token,
            )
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

        if obj.get("type") == "answer" or (
                "answer" in obj and "tool" not in obj and not obj.get("done")):
            # A plain conversational reply — no tool ran.
            text = str(obj.get("text") or obj.get("answer") or "").strip()
            if text and text.lower() not in (
                "<your natural-language reply>",
                "<your natural-language reply here>",
                "your natural-language reply",
            ):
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
            # Route through the `done` tool so the verification gate applies
            # to the JSON protocol exactly as it does to native tool calls.
            args = {"summary": str(answer or "")}
            unverified = obj.get("unverified")
            if unverified:
                args["unverified"] = str(unverified)
            return dispatch(self.ctx, "done", args)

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