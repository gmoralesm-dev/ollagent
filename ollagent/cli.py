"""Command-line entry point for Ollagent.

Two modes:
  ollagent "task text"                    # one-shot task
  ollagent                                # interactive session

Stop & resume (like Agy / Cline):
  Ctrl+C            stops the current task (analogous to their Stop button)
  'exit' / 'quit'   exits and auto-saves the conversation so you can resume
  run ollagent again in the same folder to pick the session back up
  'new'             starts a fresh conversation

Use --yolo to fully auto-approve writes/commands (throwaway folders only).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import select
import sys
import time

from . import __version__
from . import gpu
from .agent import Agent
from .client import Ollama, OllamaError
from .config import Config, from_env

_DEFAULT_SESSION = ".ollagent_session.json"


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ollagent",
        description="A local terminal agent for your Ollama models.",
    )
    p.add_argument("task", nargs="*",
                   help="Task to run. If omitted, enters interactive session.")
    p.add_argument("--model", default=None,
                   help=f"Ollama model name (default: {Config().model}).")
    p.add_argument("--url", default=None,
                   help=f"Ollama server URL (default: {Config().ollama_url}).")
    p.add_argument("--ctx", type=int, default=None,
                   help="Context window in tokens.")
    p.add_argument("--temp", type=float, default=None,
                   help="Sampling temperature (default: 0.1).")
    p.add_argument("--max-iterations", type=int, default=None,
                   help="Cap on tool-call loop iterations.")
    p.add_argument("--think", dest="think", action="store_true", default=False,
                   help="Enable the model's thinking/reasoning phase "
                        "(default: off — small models can exhaust the "
                        "context window thinking).")
    p.add_argument("--yolo", action="store_true",
                   help="Auto-approve all file writes and shell commands.")
    p.add_argument("--no-sandbox", action="store_true",
                   help="Allow file access outside the workspace.")
    p.add_argument("--no-verify-gate", action="store_true",
                   help="Let the model call done without a command running "
                        "after its last edit (the check is on by default).")
    p.add_argument("--cwd", default=None,
                   help="Workspace directory to operate in (default: current).")
    p.add_argument("--session", default=None,
                   help="Session file to load/save "
                        "(default: <workspace>/.ollagent_session.json).")
    p.add_argument("--fresh", action="store_true",
                   help="Ignore any saved session; start fresh.")
    p.add_argument("--chat", action="store_true",
                   help="Force conversational mode (no tools) even for tasks. "
                        "Questions are auto-detected as chat without this flag.")
    p.add_argument("--list-models", action="store_true",
                   help="List models on the Ollama server and exit.")
    p.add_argument("--gpu", action="store_true",
                   help="Report GPU/VRAM status, how much of each loaded model "
                        "is offloaded, and which installed models fit in VRAM, "
                        "then exit.")
    p.add_argument("--benchmark", nargs="?", const="", default=None,
                   metavar="MODEL",
                   help="Measure real tokens/second and the GPU offload ratio "
                        "for MODEL (default: the configured model), then exit.")
    p.add_argument("--auto-fit", action="store_true",
                   help="Shrink --ctx automatically so the model fits in VRAM "
                        "and stays on the GPU.")
    p.add_argument("--no-gpu-check", action="store_true",
                   help="Skip the startup warning about CPU-bound inference.")
    p.add_argument("--keepalive", default=None, metavar="DURATION",
                   help="Keep the model loaded between runs (e.g. 30m, or -1 "
                        "for forever). Default: the server's own setting.")
    p.add_argument("--plan", choices=["auto", "always", "off"], default=None,
                   help="Task decomposition mode. 'auto' (default): split complex "
                        "tasks into subtasks automatically. 'always': always plan. "
                        "'off': classic single-loop behaviour.")
    p.add_argument("--stream", dest="stream", action="store_true", default=None,
                   help="Stream model output in real time (default: on).")
    p.add_argument("--no-stream", dest="stream", action="store_false",
                   help="Disable streaming output.")
    p.add_argument("--tokens", dest="tokens", action="store_true", default=None,
                   help="Show token usage after each turn (default: on).")
    p.add_argument("--no-tokens", dest="tokens", action="store_false",
                   help="Hide token usage.")
    p.add_argument("--reflexion", dest="reflexion", action="store_true", default=None,
                   help="Self-evaluation and retry loop on task failure (default: on).")
    p.add_argument("--no-reflexion", dest="reflexion", action="store_false",
                   help="Disable reflexion loop.")
    p.add_argument("--fast-model", default=None,
                   help="Small/fast model for planning, reflexion, and compression.")
    p.add_argument("--watch", nargs="?", const=".", default=None, metavar="PATH",
                   help="Watch PATH for file changes and re-run task automatically.")
    return p


# Common coding/tool-requiring verbs. If any appear, treat as a task even if
# it happens to end in '?'. Keeps chat auto-detection conservative.
_ACTION_HINTS = (
    "create", "creat", "write", "make", "build", "fix", "repair", "edit", "read",
    "search", "find", "run", "delete", "remove", "add", "install", "test",
    "refactor", "update", "change", "generate", "list", "show", "check",
    "execute", "save", "implement", "mkdir", "touch",
    "compile", "download", "clone", "commit", "patch", "modify",
    "browse", "google", "web", "internet", "fetch", "lookup", "online", "url",
    "wake", "schedule", "remember", "remind", "sleep",
)

_QUESTION_HINTS = (
    "what", "why", "who", "how", "when", "where", "which", "explain",
    "define", "describe", "tell me", "meaning of", "what is", "what does",
    "difference between", "is it", "how do i", "can you explain",
)


def _is_casual_greeting(text: str) -> bool:
    """Detect if input is a simple conversational greeting or pleasantry."""
    t = text.strip().lower()
    cleaned = re.sub(r"[^\w\s]", "", t).strip()
    if not cleaned:
        return False
    common_phrases = {
        "hi", "hello", "hey", "how are you", "how are u", "how r u",
        "hows it going", "good morning", "good evening", "good afternoon",
        "thanks", "thank you", "thx", "who are you", "what can you do",
        "sup", "yo", "hi there", "hello there", "hi how are you",
        "hi how are u", "hello how are you", "hello how are u", "hey how are you",
        "hey how are u", "hey hows it going", "how are you doing", "how are you doing today"
    }
    if cleaned in common_phrases:
        return True
    parts = cleaned.split()
    if len(parts) <= 6:
        greeting_words = {
            "hi", "hello", "hey", "there", "good", "morning", "evening",
            "afternoon", "how", "are", "you", "u", "r", "doing", "today",
            "going", "hows"
        }
        if all(w in greeting_words for w in parts):
            return True
    return False


def _is_conversational(text: str) -> bool:
    """Return True if text is chit-chat, greeting, roleplay, persona, or a general question."""
    if _is_casual_greeting(text):
        return True
    t = text.strip().lower()
    cleaned = re.sub(r"[^\w\s]", " ", t)
    words = set(cleaned.split())
    # Action verbs definitely mean an agent/coding/shell task
    has_action = any(
        w in _ACTION_HINTS or any(w.startswith(h) for h in _ACTION_HINTS if len(h) >= 4)
        for w in words
    )
    if has_action:
        return False
    # Roleplay / persona / conversational phrases
    roleplay_hints = {
        "roleplay", "pretend", "persona", "character", "simulate",
        "samantha", "girl", "boy", "friend", "girlfriend", "boyfriend",
    }
    if any(h in words for h in roleplay_hints):
        return True
    if any(phrase in t for phrase in (
        "role play", "act as", "pretend to", "pretend you", "ur name",
        "your name", "you are a", "you're a", "talk to me", "wanna chat",
        "lets chat", "let's chat"
    )):
        return True
    return _looks_like_question(text)


def _looks_like_question(text: str) -> bool:
    """Heuristic: is this message a casual question rather than a task?"""
    t = text.strip().lower()
    if not t:
        return False
    # Explicit action words → treat as a coding task (even if phrased as a Q).
    words = set(re.findall(r"\b\w+\b", t))
    has_action = any(
        w in _ACTION_HINTS or any(w.startswith(h) for h in _ACTION_HINTS if len(h) >= 4)
        for w in words
    )
    if has_action:
        return False
    # Starts with a question word, or ends with a '?'.
    if t.endswith("?"):
        return True
    first = t.split()[0] if t.split() else ""
    return any(first.startswith(q) or t.startswith(q) for q in _QUESTION_HINTS)


def _apply_args(cfg: Config, args: argparse.Namespace) -> None:
    if args.model:
        cfg.model = args.model
    if args.url:
        cfg.ollama_url = args.url
    if args.ctx:
        cfg.num_ctx = args.ctx
    if args.temp is not None:
        cfg.temperature = args.temp
    if args.max_iterations:
        cfg.max_iterations = args.max_iterations
    if args.yolo:
        cfg.auto_approve = True
    if args.no_sandbox:
        cfg.sandbox = False
    if getattr(args, "no_verify_gate", False):
        cfg.verify_gate = False
    if args.cwd:
        raw = args.cwd.strip()
        cfg.workspace = os.path.abspath(raw)
        looks_like_word = (
            os.sep not in raw
            and not raw.startswith(".")
            and not os.path.isdir(raw)
        )
        if looks_like_word and args.task:
            # `--cwd what is a script?` → argparse ate "what" as the folder,
            # leaving "is a script?" as the task. Flag it so the user isn't
            # confused about the split / the folder it just created.
            print(
                f"\033[33m[tip] '--cwd {raw}' does not look like an existing folder "
                f"and is being treated as the workspace.\n"
                f"      If you meant '{raw}' as the start of your task instead, "
                f"drop --cwd or quote the whole task.\033[0m",
                file=sys.stderr,
            )
        os.makedirs(cfg.workspace, exist_ok=True)
    if args.chat:
        cfg.chat = True
    if args.think:
        cfg.think = args.think
    if args.auto_fit:
        cfg.auto_fit = True
    if args.no_gpu_check:
        cfg.gpu_check = False
    if args.keepalive:
        cfg.keep_alive = args.keepalive
    if args.plan:
        cfg.plan_mode = args.plan
    if args.stream is not None:
        cfg.stream = args.stream
    if args.tokens is not None:
        cfg.show_tokens = args.tokens
    if args.reflexion is not None:
        cfg.reflexion = args.reflexion
    if args.fast_model:
        cfg.fast_model = args.fast_model
# -- session persistence ------------------------------------------------

def _session_looks_stale(messages: list) -> bool:
    """Return True if the session looks like old-format pure-chat history.

    Old sessions (pre-v0.6) had the assistant replying in plain prose with no
    tool calls and no JSON protocol.  Loading them into the new agent loop
    confuses small models because the history contradicts the new system prompt.
    We detect this by checking whether *any* assistant message is a valid JSON
    object matching the agent protocol or has native tool_calls — if none are,
    the session is chat-only.
    """
    import json as _json
    assistant_msgs = [m for m in messages if m.get("role") == "assistant"]
    if not assistant_msgs:
        return False          # empty history is fine
    for m in assistant_msgs:
        # Native tool-calls present → new-format session
        if m.get("tool_calls"):
            return False
        c = str(m.get("content") or "").strip()
        if not c:
            continue
        try:
            obj = _json.loads(c)
            if isinstance(obj, dict) and (
                "tool" in obj or "done" in obj or obj.get("type") == "answer"
            ):
                return False  # found at least one protocol message → not stale
        except _json.JSONDecodeError:
            pass
    return True   # all assistant messages are plain prose → old chat session


def _load_session(path: str) -> list:
    """Return saved messages from a session file, or [] if none/invalid."""
    if not path or not os.path.isfile(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        msgs = data.get("messages")
        if not isinstance(msgs, list):
            return []
        return [m for m in msgs if isinstance(m, dict)]
    except (OSError, json.JSONDecodeError):
        return []


def _save_session(path: str, cfg: Config, messages) -> None:
    try:
        dirname = os.path.dirname(os.path.abspath(path))
        if dirname:
            os.makedirs(dirname, exist_ok=True)
    except OSError:
        pass
    payload = {
        "version": __version__,
        "model": cfg.model,
        "url": cfg.ollama_url,
        "workspace": cfg.workspace,
        "messages": messages,
    }
    try:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
    except OSError as exc:
        print(f"\033[31m[could not save session: {exc}]\033[0m")


def _banner(cfg: Config, session_file: str, resumed: bool,
            llm: Optional[Ollama] = None) -> None:
    print("=" * 58)
    print(" Ollagent — local terminal agent for Ollama")
    print("=" * 58)
    print(f" model     : {cfg.model}")
    print(f" server    : {cfg.ollama_url}")
    print(f" workspace : {cfg.workspace}")
    print(f" session   : {session_file} ({'resumed' if resumed else 'new'})")
    print(f" context   : {cfg.num_ctx} tokens | temp {cfg.temperature} "
          f"| think {'on' if cfg.think else 'off'}")
    gpus = gpu.probe_gpus()
    if gpus:
        g = gpus[0]
        resident = None
        if llm:
            for m in gpu.loaded_models(llm):
                if m.name == cfg.model or m.name.startswith(cfg.model + ":"):
                    resident = m
                    break
        if resident:
            pct_str = f"{resident.offload_pct:.0f}% GPU"
            vram_gb = resident.size_vram / (1024**3)
            print(f" gpu       : {g.name} ({pct_str} — {vram_gb:.1f} GB in VRAM, {g.free_mb / 1024:.1f} GB free)")
        else:
            usable = gpu.usable_vram_mb(gpus, cfg.reserve_vram_mb)
            size = gpu._download_size(llm, cfg.model) if llm else 0
            verdict, _ = gpu.fit_verdict(gpu.predict_resident_mb(size), usable)
            if verdict in ("gpu", "tight") and not gpu.is_vision_model(cfg.model):
                status_note = "ready for 100% GPU offload (loads on 1st prompt)"
            elif gpu.is_vision_model(cfg.model):
                status_note = "vision model: Vulkan forces CPU"
            else:
                status_note = "too large for VRAM: runs on CPU"
            print(f" gpu       : {g.name} ({g.free_mb / 1024:.1f} GB free — {status_note})")
    else:
        print(" gpu       : none detected (inference runs on the CPU)")
    print(f" approve   : {'auto (--yolo)' if cfg.auto_approve else 'prompted'}")
    print(f" verify    : {'gate on (done needs a run after the last edit)' if cfg.verify_gate else 'off'}")
    print(" Ctrl+C stops the current task; 'exit' quits & saves for later.")
    print(" Agent mode by default (web + tools). 'chat' = no tools. 'help' for commands.")
    print()


def _run_interactive(agent: Agent, cfg: Config, session_file: str,
                     resumed: bool) -> None:
    _banner(cfg, session_file, resumed, llm=agent.llm)
    while True:
        # Check if there is an autonomous wake schedule due
        due_wake = agent.scheduler.pop_due_wake()
        if due_wake:
            print(f"\n\033[35m[autonomous wake] Triggered scheduled check: '{due_wake.reason}'\033[0m")
            task = f"[Autonomous wake-up check]: {due_wake.reason}. Review current state, inspect what you need, record any findings into SELF.md with 'remember', and provide a brief status."
        else:
            try:
                # If a schedule is pending and stdin is a terminal, wait with timeout
                next_wake_sec = agent.scheduler.time_until_next_wake()
                if sys.stdin.isatty() and next_wake_sec is not None:
                    sys.stdout.write("\n\033[1mollagent> \033[0m")
                    sys.stdout.flush()
                    # Wait for user input or wake timer
                    timeout = min(1.0, max(0.1, next_wake_sec))
                    rlist, _, _ = select.select([sys.stdin], [], [], timeout)
                    if not rlist:
                        continue
                    task = sys.stdin.readline().strip()
                else:
                    task = input("\n\033[1mollagent> \033[0m").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nBye — session saved for later.")
                _save_session(session_file, cfg, agent.history())
                break
        if not task:
            continue
        low = task.lower()
        if low in ("exit", "quit", "q", "stop"):
            print("Bye — session saved. Run ollagent here again to resume.")
            _save_session(session_file, cfg, agent.history())
            break
        if low == "new":
            agent.new()
            print("Fresh conversation started.")
            continue
        if low in ("chat", "/chat"):
            cfg.chat = True
            agent.chat_mode = True
            print("Switched to chat mode (conversational, no tools).")
            continue
        if low in ("agent", "/agent", "task", "/task"):
            cfg.chat = False
            agent.chat_mode = False
            print("Switched to agent mode (tools enabled: read/write files, web search, run commands).")
            continue
        if low in ("auto", "/auto"):
            cfg.chat = False
            print("Switched to auto mode (agent loop handles everything; chat only when forced).")
            continue
        if low in ("help", "/help", "?"):
            print("Commands:")
            print("  agent / /agent        switch to agent mode (tools + web enabled — DEFAULT)")
            print("  chat / /chat          switch to chat mode (conversational only, no tools)")
            print("  auto / /auto          switch to auto mode (agent loop handles everything)")
            print("  plan                  enable Plan-and-Execute (auto-decompose complex tasks)")
            print("  plan always           always decompose every task into subtasks")
            print("  plan off              disable planning (classic single-loop)")
            print("  branch <name>         branch session to .ollagent_session_<name>.json")
            print("  self                  view current self-identity journal (SELF.md)")
            print("  schedules             view pending self-scheduled wake triggers")
            print("  memory                show persistent facts remembered across sessions")
            print("  remember <k>=<v>      store a fact manually in persistent memory")
            print("  forget <k>            remove a fact from persistent memory")
            print("  stream on/off         toggle real-time token streaming")
            print("  reflexion on/off      toggle self-critique & retry on task failure")
            print("  model [name]          switch model or list available models (like /model)")
            print("  new                   clear conversation history and start fresh")
            print("  exit / quit / q       save session and exit")
            continue
        if low in ("model", "/model"):
            models = agent.llm.list_models()
            if not models:
                print("Could not retrieve models (is Ollama running?).")
            else:
                gpus = gpu.probe_gpus()
                usable = gpu.usable_vram_mb(gpus, cfg.reserve_vram_mb) if gpus else 0
                print("Installed models:")
                for m in models:
                    m_name = m.get("name") or m.get("model") or str(m)
                    size_gb = (m.get("size", 0) or 0) / (1024**3)
                    caps = m.get("details", {}).get("capabilities", []) or m.get("capabilities", [])
                    caps_str = ", ".join(caps) if caps else ""
                    tag = f" ({caps_str})" if caps_str else ""
                    active = "  * " if m_name == cfg.model else "    "
                    suffix = " \033[92m(active)\033[0m" if m_name == cfg.model else ""
                    if gpu.is_vision_model(m):
                        proc_tag = " \033[33m[CPU - vision]\033[0m"
                    elif "cloud" in m_name.lower():
                        proc_tag = " \033[36m[cloud]\033[0m"
                    else:
                        vd, _ = gpu.fit_verdict(gpu.predict_resident_mb(m.get("size", 0) or 0), usable)
                        if vd in ("gpu", "tight"):
                            proc_tag = " \033[32m[GPU]\033[0m"
                        else:
                            proc_tag = " \033[33m[CPU]\033[0m"
                    print(f"{active}{m_name:<42} {size_gb:>5.2f} GB{proc_tag}{tag}{suffix}")
                print("\nTo switch: model <name> (e.g. model qwen2.5-coder:3b)")
            continue
        if low.startswith("model ") or low.startswith("/model "):
            target = task.strip().split(maxsplit=1)[1].strip()
            if target:
                models = agent.llm.list_models()
                model_names = [m.get("name") or m.get("model") or str(m) for m in models]
                matched = None
                for mn in model_names:
                    if target.lower() == mn.lower():
                        matched = mn
                        break
                if not matched:
                    candidates = [mn for mn in model_names if target.lower() in mn.lower()]
                    if len(candidates) == 1:
                        matched = candidates[0]
                    elif len(candidates) > 1:
                        print(f"Ambiguous model name '{target}'. Matching candidates:")
                        for c in candidates:
                            print(f"  • {c}")
                        continue
                    else:
                        matched = target
                agent.switch_model(matched)
                fitted = gpu.suggest_ctx(cfg, agent.llm, matched)
                if fitted and fitted != cfg.num_ctx:
                    cfg.num_ctx = fitted
                    print(f"\033[90m[auto-fit] adjusted num_ctx to {fitted} for VRAM\033[0m")
                tool_note = "native tools" if agent.native_tools else "JSON prompt"
                print(f"\033[92m[switched to model: {matched} ({tool_note}, ctx: {cfg.num_ctx})]\033[0m")
                gpu_warn = gpu.startup_warning(cfg, agent.llm, matched)
                if gpu_warn:
                    print(f"\033[33m[gpu] {gpu_warn}\033[0m")
            continue
        if low in ("plan", "/plan", "plan auto"):
            cfg.plan_mode = "auto"
            print("Plan mode: auto — complex tasks will be decomposed automatically.")
            continue
        if low in ("plan always", "/plan always"):
            cfg.plan_mode = "always"
            print("Plan mode: always — every task will be decomposed into subtasks.")
            continue
        if low in ("plan off", "/plan off", "noplan", "/noplan"):
            cfg.plan_mode = "off"
            print("Plan mode: off — classic single agent loop, no decomposition.")
            continue
        if low in ("stream on", "/stream on"):
            cfg.stream = True
            print("Token streaming: ON")
            continue
        if low in ("stream off", "/stream off"):
            cfg.stream = False
            print("Token streaming: OFF")
            continue
        if low in ("reflexion on", "/reflexion on"):
            cfg.reflexion = True
            print("Reflexion loop: ON")
            continue
        if low in ("reflexion off", "/reflexion off"):
            cfg.reflexion = False
            print("Reflexion loop: OFF")
            continue
        if low.startswith("branch ") or low.startswith("/branch "):
            bname = task.strip().split(maxsplit=1)[1].strip()
            if bname:
                bfile = os.path.join(cfg.workspace, f".ollagent_session_{bname}.json")
                _save_session(bfile, cfg, agent.history())
                print(f"\033[92m[branched session saved to {bfile}]\033[0m")
            continue
        if low in ("self", "/self"):
            content = agent.self_identity.get_content()
            print(f"\033[36m--- SELF IDENTITY ({agent.self_identity.path}) ---\033[0m")
            print(content)
            print("\033[36m--------------------------------------------\033[0m")
            continue
        if low in ("schedules", "/schedules"):
            schedules = agent.scheduler.list_schedules()
            if not schedules:
                print("No pending wake schedules.")
            else:
                print("Pending wake schedules:")
                now = time.time()
                for s in schedules:
                    remaining = max(0, int(s.wake_at - now))
                    print(f"  • [{s.id}] in {remaining}s: '{s.reason}'")
            continue
        if low in ("memory", "/memory"):
            facts = agent.memory.facts
            if not facts:
                print("Memory is empty (no stored facts).")
            else:
                print("Persistent memory:")
                for k, v in facts.items():
                    print(f"  {k}: {v}")
            continue
        if low.startswith("remember ") or low.startswith("/remember "):
            arg = task.strip().split(maxsplit=1)[1].strip()
            if "=" in arg:
                rk, _, rv = arg.partition("=")
                agent.memory.set(rk.strip(), rv.strip())
                agent.memory.save()
                print(f"Remembered: {rk.strip()} = {rv.strip()}")
            else:
                print("Usage: remember <key>=<value>")
            continue
        if low.startswith("forget ") or low.startswith("/forget "):
            fk = task.strip().split(maxsplit=1)[1].strip()
            if agent.memory.forget(fk):
                agent.memory.save()
                print(f"Forgot: {fk}")
            else:
                print(f"'{fk}' was not found in memory.")
            continue

        # Route: conversational prompts, greetings, questions, or roleplay bypass
        # heavy tool schemas for instant streaming replies.
        # Also, if the model has NO native tool support and the user hasn't specified
        # an action verb, route to conversational mode so it replies naturally.
        words_in_task = set(re.findall(r"\b\w+\b", task.lower()))
        is_chat_turn = (
            _is_conversational(task)
            or (not agent.native_tools and not any(w in _ACTION_HINTS for w in words_in_task))
        )
        if not cfg.chat and is_chat_turn:
            agent.chat_mode = True
        else:
            agent.chat_mode = cfg.chat

        try:
            final = agent.run(task)
        except OllamaError as exc:
            print(f"\033[31m{exc}\033[0m")
            continue

        if agent.last_stopped:
            print("\n[task stopped] say a new instruction to resume, "
                  "or 'exit' to quit.\n")
            agent.last_stopped = False
        elif final and not getattr(agent, "streamed_this_turn", False):
            print(f"\n{final}")
        elif getattr(agent, "streamed_this_turn", False):
            print()

        if getattr(cfg, "show_tokens", True):
            tok = getattr(agent, "last_tokens", {})
            p_tok = tok.get("prompt_tokens", 0)
            c_tok = tok.get("completion_tokens", 0)
            if p_tok or c_tok:
                print(f"\033[90m[tokens: {c_tok} gen, {p_tok} prompt]\033[0m")

        _save_session(session_file, cfg, agent.history())


def main(argv=None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    cfg = from_env()
    _apply_args(cfg, args)

    llm = Ollama(cfg)

    if args.list_models:
        models = llm.list_models()
        if models:
            print("Available models:")
            for m in models:
                print(f"  {m}")
        else:
            print("Could not list models (is Ollama running?).")
        return 0

    if not llm.ping():
        print(
            f"\033[31mCould not reach Ollama at {cfg.ollama_url}.\033[0m\n"
            "  • Start it with `ollama start` (or `ollama serve`).\n"
            "  • If hosted elsewhere, pass --url and --model.\n"
            "  • Verify the model name with `ollama list`."
        )
        return 1

    if args.gpu:
        print(gpu.report(cfg, llm))
        return 0

    # Evict any other models from VRAM so the target model gets 100% of the GPU budget
    for rm in llm.running_models():
        rm_name = rm.get("name") or rm.get("model") or ""
        if rm_name and rm_name != cfg.model and not rm_name.startswith(cfg.model + ":"):
            llm.unload_model(rm_name)

    if args.benchmark is not None:
        bench_model = args.benchmark or cfg.model
        ctx_note = f"num_ctx={args.ctx}" if args.ctx else "auto num_ctx"
        print(f"\033[90m[benchmark] {bench_model} - generating up to 96 "
              f"tokens ({ctx_note})...\033[0m")
        try:
            result = gpu.benchmark(cfg, llm, model=bench_model,
                                   num_ctx=args.ctx)
        except OllamaError as exc:
            print(f"\033[31m{exc}\033[0m")
            return 1
        print(gpu.format_benchmark(result))
        return 0

    # GPU-aware defaults: shrink the context until the model fits in VRAM,
    # and say so up front when the request is going to be CPU-bound anyway.
    fitted = gpu.suggest_ctx(cfg, llm)
    if fitted is None:
        if cfg.auto_fit:
            print("\033[33m[auto-fit] no VRAM budget for this model - "
                  "keeping --ctx as it is.\033[0m")
    elif fitted != cfg.num_ctx:
        print(f"\033[90m[auto-fit] num_ctx {cfg.num_ctx} -> {fitted} "
              f"(so the model fits in VRAM)\033[0m")
        cfg.num_ctx = fitted

    if cfg.gpu_check:
        warning = gpu.startup_warning(cfg, llm)
        if warning:
            print(f"\033[33m[gpu] {warning}\033[0m")

    interactive = not bool(args.task)
    session_file = None
    if args.session:
        session_file = args.session
    elif interactive:
        session_file = os.path.join(cfg.workspace, _DEFAULT_SESSION)

    loaded_messages = []
    if session_file and not args.fresh:
        loaded_messages = _load_session(session_file)
        if loaded_messages:
            if _session_looks_stale(loaded_messages):
                print(
                    f"\033[33m[session] Loaded {len(loaded_messages)} messages from "
                    f"{session_file}, but they look like old-format chat history\n"
                    f"  (pre-v0.6, no tool-call protocol). This may confuse the model.\n"
                    f"  Tip: type 'new' to start a fresh session, or run with --fresh.\033[0m"
                )
            else:
                print(f"\033[90m[resumed session: {len(loaded_messages)} messages "
                      f"from {session_file}]\033[0m")

    agent = Agent(cfg, history=loaded_messages)

    if args.task:
        task = " ".join(args.task)
        # Casual greetings bypass tool schemas for instant response
        if not cfg.chat and _is_casual_greeting(task):
            agent.chat_mode = True
        else:
            agent.chat_mode = cfg.chat
        print(f"\033[90m[task] {task}\033[0m")
        try:
            final = agent.run(task)
        except OllamaError as exc:
            print(f"\033[31m{exc}\033[0m")
            return 1
        if final and not agent.last_stopped and not getattr(agent, "streamed_this_turn", False):
            print(f"\n\033[92m==\033[0m{final}")
        elif getattr(agent, "streamed_this_turn", False):
            print()
        elif agent.last_stopped:
            print("\n[task stopped mid-way]")

        if getattr(cfg, "show_tokens", True):
            tok = getattr(agent, "last_tokens", {})
            p_tok = tok.get("prompt_tokens", 0)
            c_tok = tok.get("completion_tokens", 0)
            if p_tok or c_tok:
                print(f"\033[90m[tokens: {c_tok} gen, {p_tok} prompt]\033[0m")

        if session_file:
            _save_session(session_file, cfg, agent.history())
            print(f"\033[90m[session saved to {session_file}]\033[0m")

        if args.watch:
            import time
            watch_target = os.path.abspath(args.watch)
            def _poll(p: str) -> dict:
                m = {}
                if os.path.isfile(p):
                    try: m[p] = os.path.getmtime(p)
                    except OSError: pass
                    return m
                for r, _, fls in os.walk(p):
                    if any(part.startswith(".") for part in r.split(os.sep)):
                        continue
                    for f in fls:
                        if not f.startswith("."):
                            fp = os.path.join(r, f)
                            try: m[fp] = os.path.getmtime(fp)
                            except OSError: pass
                return m
            print(f"\n\033[90m[watch] Watching {watch_target} for changes... (Ctrl+C to exit)\033[0m")
            last_mtimes = _poll(watch_target)
            try:
                while True:
                    time.sleep(1.0)
                    cur = _poll(watch_target)
                    changed = [f for f, mt in cur.items() if f not in last_mtimes or last_mtimes[f] != mt]
                    if changed:
                        print(f"\n\033[36m[watch] Change detected in {os.path.basename(changed[0])} — re-running task...\033[0m")
                        last_mtimes = cur
                        agent.run(task)
            except KeyboardInterrupt:
                print("\n[watch mode exited]")
        return 0

    _run_interactive(agent, cfg, session_file, bool(loaded_messages))
    return 0


if __name__ == "__main__":
    sys.exit(main())