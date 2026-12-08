"""Tool implementations + registry for the agent.

These are the "hands" of the agent. Ollama (the brain) proposes JSON tool
calls; these functions do the actual filesystem + shell work and return
text observations back to the model.
"""
from __future__ import annotations

import html
import os
import re
import shutil
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, List, Optional

from .config import Config

# ---------------------------------------------------------------------------
# In-session tool result cache (avoids redundant HTTP calls within one task)
# ---------------------------------------------------------------------------
_cache: Dict[str, str] = {}
_CACHE_MAX = 50


def _cache_get(key: str) -> Optional[str]:
    return _cache.get(key)


def _cache_set(key: str, val: str) -> None:
    if len(_cache) >= _CACHE_MAX:
        oldest = next(iter(_cache))
        del _cache[oldest]
    _cache[key] = val


def clear_tool_cache() -> None:
    """Clear all cached tool results (call on 'new' or session start)."""
    _cache.clear()

# JSON schema for each tool (also used to build the model prompt).
TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "name": "read_file",
        "description": "Read a text file (optionally a line range). Returns file contents.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "start_line": {"type": "integer", "description": "1-based first line."},
                "end_line": {"type": "integer", "description": "1-based last line."},
            },
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": "Create a new file or completely overwrite an existing one.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string", "description": "Full file content."},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "edit_file",
        "description": "Replace an exact string within a file. Prefer over rewriting whole files. replace_all replaces every occurrence.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "old_string": {"type": "string"},
                "new_string": {"type": "string"},
                "replace_all": {"type": "boolean"},
            },
            "required": ["path", "old_string", "new_string"],
        },
    },
    {
        "name": "list_files",
        "description": "List files in a directory. Recursive by default.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "recursive": {"type": "boolean"},
                "depth": {"type": "integer"},
            },
            "required": [],
        },
    },
    {
        "name": "search_files",
        "description": "Regex search over files. Uses ripgrep if available, else a built-in walker.",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "path": {"type": "string"},
                "file_pattern": {"type": "string", "description": "Optional glob, e.g. '*.py'."},
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "web_search",
        "description": "Search the web for up-to-date information, documentation, news, or answers. Returns top titles, URLs, and summaries.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query."},
                "max_results": {"type": "integer", "description": "Number of results (default 5, max 10)."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "fetch_web_page",
        "description": "Fetch and read the content of a web page URL. Returns clean extracted text.",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Web page URL (e.g. https://example.com)."},
                "max_chars": {"type": "integer", "description": "Maximum characters to return (default 4000)."},
            },
            "required": ["url"],
        },
    },
    {
        "name": "run_command",
        "description": "Run a shell command and capture stdout/stderr. For builds, tests, git, scripts.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout": {"type": "integer", "description": "Seconds (default 60)."},
            },
            "required": ["command"],
        },
    },
    {
        "name": "remember",
        "description": "Record a persistent learning, reflection, preference, or fact into your self-identity journal (SELF.md). You own this notebook across sessions.",
        "parameters": {
            "type": "object",
            "properties": {
                "reflection": {"type": "string", "description": "The thought, realization, learned preference, or note to remember."},
                "section": {"type": "string", "description": "Optional section header, e.g. 'Learnings', 'User Preferences', 'Project Observations'."},
            },
            "required": ["reflection"],
        },
    },
    {
        "name": "rewrite_self_section",
        "description": (
            "Replace a whole section of your SELF.md journal, or create a new one. "
            "Use this to consolidate or correct what 'remember' has appended, which "
            "only ever adds lines. Pass the complete new body: anything you leave "
            "out is removed."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "section": {"type": "string", "description": "Section heading without the '## ', e.g. 'My Notes & Learnings'."},
                "content": {"type": "string", "description": "The complete new body for that section, markdown bullets included."},
            },
            "required": ["section", "content"],
        },
    },
    {
        "name": "schedule_wake",
        "description": "Schedule yourself to wake up autonomously after a delay (in seconds) to check or do something with a specific reason.",
        "parameters": {
            "type": "object",
            "properties": {
                "delay_seconds": {"type": "number", "description": "Number of seconds until wake up (e.g. 60, 300, 3600)."},
                "reason": {"type": "string", "description": "Why you want to wake up and what you plan to check."},
            },
            "required": ["delay_seconds", "reason"],
        },
    },
    {
        "name": "done",
        "description": (
            "Signal the task is finished, with a short summary. Run the "
            "build/tests (run_command) after your last edit first; if the "
            "work cannot be run here, pass 'unverified' with the reason."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "unverified": {
                    "type": "string",
                    "description": (
                        "Optional. One line saying why the change cannot be "
                        "checked by running something (e.g. 'docs only'). "
                        "Using it is honest; skipping the check silently is not."
                    ),
                },
            },
            "required": ["summary"],
        },
    },
]
class ToolResult:
    """Result of executing a tool: a text observation plus a stop/conversation flag."""
    __slots__ = ("text", "should_stop", "conversational")

    def __init__(self, text: str, should_stop: bool = False,
                 conversational: bool = False):
        self.text = text
        self.should_stop = should_stop
        # True when this is a plain conversational answer (no tool ran).
        self.conversational = conversational


class ToolError(Exception):
    """Raised when a tool call is malformed or cannot execute."""


# Small models often emit typographic ("smart") quotes instead of ASCII ones,
# which breaks code. Normalize them in written/edited file content.
_SMART_QUOTES = {
    "\u2018": "'",   # ‘
    "\u2019": "'",   # ’
    "\u201c": '"',   # “
    "\u201d": '"',   # ”
    "\u0060": "'",   # ` (backtick used as quote)
    "\u00b4": "'",   # ´
}


def _sanitize_code_text(text: str, path: str) -> str:
    """Replace smart quotes with ASCII ones for code-ish files."""
    code_exts = (
        ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".c", ".h", ".cpp",
        ".cs", ".go", ".rs", ".rb", ".php", ".sh", ".bash", ".json", ".yml",
        ".yaml", ".toml", ".html", ".css", ".sql", ".md",
    )
    lower = path.lower()
    if lower.endswith(code_exts) and any(q in text for q in _SMART_QUOTES):
        for smart, ascii_q in _SMART_QUOTES.items():
            text = text.replace(smart, ascii_q)
    return text


class ToolContext:
    """Shared state passed to every tool: config, workspace root, cwd, identity, scheduler."""

    def __init__(self, cfg: Config, workspace: str, cwd: str,
                 self_identity: Any = None, scheduler: Any = None):
        self.cfg = cfg
        self.workspace = os.path.realpath(workspace)
        self.cwd = cwd
        self.auto_approve = cfg.auto_approve
        self.sandbox = cfg.sandbox
        self.command_timeout = cfg.command_timeout
        self.self_identity = self_identity
        self.scheduler = scheduler
        # Verification bookkeeping (see `_done`): every write/edit gets a
        # sequence number, every command does too. If the last edit is newer
        # than the last command, nothing has looked at the change yet.
        self.seq = 0
        self.last_edit_seq = 0
        self.last_run_seq = -1
        self.edited_paths: List[str] = []
        self.done_refusals = 0

    def record_edit(self, path: str) -> None:
        """Note that a file changed — arms the verification gate."""
        self.seq += 1
        self.last_edit_seq = self.seq
        if path not in self.edited_paths:
            self.edited_paths.append(path)

    def record_command(self, returncode: int) -> None:
        """Note that a command ran, whatever it returned."""
        self.seq += 1
        self.last_run_seq = self.seq

    def resolve(self, path: str) -> str:
        """Resolve a possibly-relative path against the cwd (workspace)."""
        p = os.path.expanduser(os.path.expandvars(path))
        if not os.path.isabs(p):
            p = os.path.join(self.cwd, p)
        return os.path.realpath(p)

    def check_sandbox(self, path: str) -> str:
        """If sandboxing, forbid paths that escape the workspace root."""
        real = self.resolve(path)
        if self.sandbox:
            try:
                inside = os.path.commonpath([real, self.workspace]) == self.workspace
            except ValueError:
                # Different drives on Windows: no common path at all.
                inside = False
            if not inside:
                raise ToolError(
                    f"Path outside workspace sandbox: {real}\n"
                    f"Workspace is {self.workspace}. "
                    f"Re-run with --no-sandbox to allow it."
                )
        return real


def _approve(ctx: ToolContext, action: str) -> None:
    """Prompt for human approval unless in auto-approve mode."""
    if ctx.auto_approve:
        return
    print(f"\n\033[33m[approval] {action}\033[0m")
    try:
        answer = input("  Proceed? [y/N] ")
    except EOFError:
        answer = ""
    if answer.strip().lower() not in ("y", "yes"):
        raise ToolError("Action declined by user.")
# ----------------------------------------------------------------------
# Tool implementations
# ----------------------------------------------------------------------

def _read_file(ctx: ToolContext, args: Dict[str, Any]) -> ToolResult:
    path = ctx.check_sandbox(args.get("path", ""))
    if not os.path.isfile(path):
        raise ToolError(f"Not a file or does not exist: {path}")
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()
    except OSError as exc:
        raise ToolError(f"Could not read {path}: {exc}")

    start = int(args.get("start_line") or 1)
    end = int(args.get("end_line") or len(lines))
    start = max(1, min(start, len(lines)))
    end = max(start, min(end, len(lines)))
    selected = lines[start - 1:end]

    MAX_LINES = 400
    truncated = len(selected) > MAX_LINES
    if truncated:
        selected = selected[:MAX_LINES]

    body = "".join(selected).rstrip("\n")
    out = f"--- {path} (lines {start}-{end}) ---\n{body}"
    if truncated:
        out += f"\n... [truncated; file has {len(lines)} lines]"
    out += f"\n--- end of {path} ---"
    return ToolResult(out)


def _write_file(ctx: ToolContext, args: Dict[str, Any]) -> ToolResult:
    path = ctx.check_sandbox(args.get("path", ""))
    content = str(args.get("content", ""))
    content = _sanitize_code_text(content, path)
    _approve(ctx, f"WRITE FILE {path}")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(content)
    ctx.record_edit(path)
    return ToolResult(f"Wrote {len(content)} bytes to {path}")


def _edit_file(ctx: ToolContext, args: Dict[str, Any]) -> ToolResult:
    path = ctx.check_sandbox(args.get("path", ""))
    old = _sanitize_code_text(str(args.get("old_string", "")), path)
    new = _sanitize_code_text(str(args.get("new_string", "")), path)
    if not old:
        raise ToolError("edit_file requires non-empty old_string.")
    if not os.path.isfile(path):
        raise ToolError(f"Not a file or does not exist: {path}")

    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        text = fh.read()

    replace_all = bool(args.get("replace_all", False))
    if replace_all:
        count = text.count(old)
        if count == 0:
            raise ToolError(f"old_string not found in {path}.")
        text = text.replace(old, new)
    else:
        count = 1
        idx = text.find(old)
        if idx == -1:
            raise ToolError(f"old_string not found in {path}. Match indentation exactly.")
        text = text[:idx] + new + text[idx + len(old):]

    _approve(ctx, f"EDIT FILE {path} ({count} replacement(s))")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    ctx.record_edit(path)
    return ToolResult(f"Applied {count} replacement(s) in {path}")
def _list_files(ctx: ToolContext, args: Dict[str, Any]) -> ToolResult:
    path = ctx.check_sandbox(args.get("path") or ".")
    recursive = bool(args.get("recursive", True))
    depth = int(args.get("depth") or (10 if recursive else 1))
    if not os.path.isdir(path):
        raise ToolError(f"Not a directory: {path}")

    skip = {".git", "__pycache__", ".venv", "venv", "node_modules", ".next"}
    rows: List[str] = []
    base_level = path.rstrip("/").count("/")

    def walk(dirpath: str, level: int) -> None:
        try:
            entries = sorted(os.listdir(dirpath))
        except OSError as exc:
            rows.append(f"{'  ' * level}[error: {exc}]")
            return
        for name in entries:
            full = os.path.join(dirpath, name)
            if name in skip:
                continue
            indent = "  " * (dirpath.count("/") - base_level)
            if os.path.isdir(full) and not os.path.islink(full):
                rows.append(f"{indent}{name}/")
                if recursive and level < depth:
                    walk(full, level + 1)
            else:
                rows.append(f"{indent}{name}")

    walk(path, 0)
    return ToolResult("\n".join([f"--- {path} ---"] + rows))


def _search_files(ctx: ToolContext, args: Dict[str, Any]) -> ToolResult:
    pattern = str(args.get("pattern", ""))
    if not pattern:
        raise ToolError("search_files requires a pattern.")
    path = ctx.check_sandbox(args.get("path") or ".")
    file_pat = args.get("file_pattern")
    if not os.path.isdir(path):
        raise ToolError(f"Not a directory: {path}")

    regex = re.compile(pattern)
    rg = shutil.which("rg")

    if rg:
        cmd = [rg, "--line-number", "--no-heading", "-S", pattern, path]
        if file_pat:
            cmd[1:1] = ["--glob", file_pat]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60,
                              cwd=ctx.workspace)
        out = proc.stdout or proc.stderr
        if not out.strip():
            return ToolResult("No matches found.")
        return ToolResult("Matches:\n" + out[:6000])

    import fnmatch
    skip = {".git", "__pycache__", ".venv", "venv", "node_modules", ".next"}
    matches: List[str] = []
    for root, dirs, files in os.walk(path):
        dirs[:] = [d for d in dirs if d not in skip]
        for fn in files:
            if file_pat and not fnmatch.fnmatch(fn, file_pat):
                continue
            full = os.path.join(root, fn)
            try:
                with open(full, "r", encoding="utf-8", errors="ignore") as fh:
                    for i, line in enumerate(fh, 1):
                        if regex.search(line):
                            matches.append(f"{full}:{i}:{line.rstrip()}")
                            if len(matches) >= 100:
                                break
            except OSError:
                continue
        if len(matches) >= 100:
            break
    if not matches:
        return ToolResult("No matches found.")
    return ToolResult("Matches:\n" + "\n".join(matches))


def _web_search(ctx: ToolContext, args: Dict[str, Any]) -> ToolResult:
    query = str(args.get("query", "")).strip()
    if not query:
        raise ToolError("web_search requires a non-empty query.")
    max_results = int(args.get("max_results") or 5)
    max_results = max(1, min(max_results, 10))

    cache_key = f"search:{query}:{max_results}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return ToolResult(cached)

    url_lite = "https://lite.duckduckgo.com/lite/"
    data = urllib.parse.urlencode({"q": query}).encode("utf-8")
    req = urllib.request.Request(
        url_lite,
        data=data,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/115.0.0.0 Safari/537.36",
            "Content-Type": "application/x-www-form-urlencoded",
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            content = resp.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
        return ToolResult(f"Web search error: {exc}. Verify internet connection.")

    link_pat = re.compile(
        r"<a[^>]+href=[\x27\"]([^\x27\"]+)[\x27\"][^>]*class=[\x27\"]result-link[\x27\"][^>]*>(.*?)</a>",
        re.DOTALL,
    )
    snip_pat = re.compile(
        r"<td[^>]*class=[\x27\"]result-snippet[\x27\"][^>]*>(.*?)</td>",
        re.DOTALL,
    )

    links = link_pat.findall(content)
    snips = snip_pat.findall(content)

    if not links and not snips:
        return ToolResult(f"No web search results found for: {query}")

    rows = []
    limit = min(len(links), len(snips), max_results)
    for i in range(limit):
        raw_url, raw_title = links[i]
        clean_title = html.unescape(re.sub(r"<[^>]+>", "", raw_title).strip())
        raw_snip = snips[i]
        clean_snip = html.unescape(re.sub(r"<[^>]+>", "", raw_snip).strip())
        rows.append(f"{i + 1}. {clean_title}\n   URL: {raw_url}\n   Snippet: {clean_snip}")

    if not rows and links:
        for i, (raw_url, raw_title) in enumerate(links[:max_results], 1):
            clean_title = html.unescape(re.sub(r"<[^>]+>", "", raw_title).strip())
            rows.append(f"{i}. {clean_title}\n   URL: {raw_url}")

    out = f"Web search results for '{query}':\n\n" + "\n\n".join(rows)
    result_text = out[:6000]
    _cache_set(cache_key, result_text)
    return ToolResult(result_text)


def _fetch_web_page(ctx: ToolContext, args: Dict[str, Any]) -> ToolResult:
    url = str(args.get("url", "")).strip()
    if not url:
        raise ToolError("fetch_web_page requires a URL.")
    if not (url.startswith("http://") or url.startswith("https://")):
        url = "https://" + url

    max_chars = int(args.get("max_chars") or 4000)
    max_chars = max(500, min(max_chars, 12000))

    cache_key = f"fetch:{url}:{max_chars}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return ToolResult(cached)

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/115.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.8",
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            content_type = resp.headers.get("Content-Type", "")
            raw = resp.read(250_000)
            m = re.search(r"charset=([a-zA-Z0-9_-]+)", content_type)
            encoding = m.group(1) if m else "utf-8"
            try:
                text = raw.decode(encoding, errors="replace")
            except LookupError:
                text = raw.decode("utf-8", errors="replace")
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
        return ToolResult(f"Could not fetch {url}: {exc}")

    if "text/plain" in content_type or "application/json" in content_type:
        clean = text.strip()
    else:
        text = re.sub(r"(?is)<(script|style|nav|header|footer|svg|noscript)[^>]*>.*?</\1>", " ", text)
        text = re.sub(r"(?i)<(br|p|h[1-6]|li|div)[^>]*>", "\n", text)
        text = re.sub(r"<[^>]+>", " ", text)
        text = html.unescape(text)
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
        clean = "\n".join(l for l in lines if l)

    if not clean:
        return ToolResult(f"Page at {url} returned empty content.")

    if len(clean) > max_chars:
        clean = clean[:max_chars] + f"\n... [truncated; total {len(clean)} characters]"

    result_text = f"--- Content from {url} ---\n{clean}"
    _cache_set(cache_key, result_text)
    return ToolResult(result_text)


def _run_command(ctx: ToolContext, args: Dict[str, Any]) -> ToolResult:
    command = str(args.get("command", ""))
    if not command.strip():
        raise ToolError("run_command requires a command.")
    timeout = int(args.get("timeout") or ctx.command_timeout)

    _approve(ctx, f"RUN COMMAND: {command}")

    try:
        proc = subprocess.run(command, shell=True, capture_output=True, text=True,
                              timeout=timeout, cwd=ctx.cwd)
    except subprocess.TimeoutExpired as exc:
        ctx.record_command(-1)
        return ToolResult(
            f"Command timed out after {timeout}s. Partial output:\n"
            f"{exc.stdout or ''}\n{exc.stderr or ''}"
        )
    except OSError as exc:
        raise ToolError(f"Could not run command: {exc}")

    ctx.record_command(proc.returncode)
    parts = []
    if proc.stdout:
        parts.append("STDOUT:\n" + proc.stdout)
    if proc.stderr:
        parts.append("STDERR:\n" + proc.stderr)
    out = "\n".join(parts).strip() or "(no output)"
    out = f"[exit code {proc.returncode}]\n{out}"
    return ToolResult(out[:8000])


def _done(ctx: ToolContext, args: Dict[str, Any]) -> ToolResult:
    """Finish the task — but never let a summary stand in for a check.

    The system prompt already asks the model to verify its work. Small local
    models skip that step constantly: they edit a file, then call `done` with
    "I fixed it" and no command ever ran. The gate is cheap, silent when the
    work was checked, and admits an honest exception:

      - files edited after the last command  -> refuse once, ask for a run
      - `unverified` given with a reason     -> accept, and label it
      - nothing edited at all                -> not armed, accept

    It refuses at most once per turn, so a model that cannot run anything
    still finishes instead of looping; the second `done` is accepted and
    labelled `unverified` in the transcript where it is visible.
    """
    summary = str(args.get("summary", ""))
    unverified = str(args.get("unverified", "") or "").strip()

    if not unverified and ctx.cfg.verify_gate:
        unread = ctx.last_edit_seq > 0 and ctx.last_edit_seq > ctx.last_run_seq
        if unread:
            ctx.done_refusals += 1
            if ctx.done_refusals == 1:
                touched = ", ".join(ctx.edited_paths[-3:])
                return ToolResult(
                    "Not done yet: files changed after the last command ran, "
                    "so nothing has checked them.\n"
                    f"  changed: {touched}\n"
                    "Run the build, the tests, or the script itself with "
                    "run_command, then call done again. If this change "
                    "genuinely cannot be run here (docs, config for another "
                    "machine), repeat done with "
                    '\"unverified\": \"<one line why>\".'
                )
            return ToolResult(
                "TASK COMPLETE (unverified: no command ran after the last "
                f"edit). Summary: {summary}", should_stop=True
            )

    if unverified:
        return ToolResult(
            f"TASK COMPLETE (unverified: {unverified}). Summary: {summary}",
            should_stop=True,
        )
    return ToolResult(f"TASK COMPLETE. Summary: {summary}", should_stop=True)


def _remember(ctx: ToolContext, args: Dict[str, Any]) -> ToolResult:
    reflection = str(args.get("reflection", "")).strip()
    if not reflection:
        raise ToolError("remember requires a non-empty reflection string.")
    section = args.get("section")
    if section:
        section = str(section).strip()
    if ctx.self_identity is not None:
        ctx.self_identity.append_reflection(reflection, section=section)
        return ToolResult(f"Recorded into your persistent SELF.md: '{reflection}'")
    return ToolResult("Self-identity store not initialized.")


def _rewrite_self_section(ctx: ToolContext, args: Dict[str, Any]) -> ToolResult:
    section = str(args.get("section", "")).strip()
    content = args.get("content")
    if not section:
        raise ToolError(
            "rewrite_self_section requires a 'section' heading, e.g. 'My Notes & Learnings'."
        )
    if content is None or not str(content).strip():
        raise ToolError(
            "rewrite_self_section refuses to blank a section. Pass the full new "
            "body, keeping every line you want to survive."
        )
    content = str(content)
    if ctx.self_identity is None:
        return ToolResult("Self-identity store not initialized.")
    existed = ctx.self_identity.rewrite_section(section, content)
    verb = "Rewrote" if existed else "Created"
    return ToolResult(
        f"{verb} SELF.md section '## {section}' "
        f"({len(content.strip())} chars). Other sections untouched."
    )


def _schedule_wake(ctx: ToolContext, args: Dict[str, Any]) -> ToolResult:
    try:
        delay = float(args.get("delay_seconds", 60))
    except (ValueError, TypeError):
        delay = 60.0
    reason = str(args.get("reason", "")).strip() or "Autonomous wake check"
    if ctx.scheduler is not None:
        wake_id = ctx.scheduler.schedule(delay, reason)
        return ToolResult(
            f"Scheduled wake-up '{wake_id}' in {int(delay)}s with reason: '{reason}'."
        )
    return ToolResult("Scheduler not active.")


# ----------------------------------------------------------------------
# Registry / dispatch
# ----------------------------------------------------------------------

TOOLS: Dict[str, Callable[[ToolContext, Dict[str, Any]], ToolResult]] = {
    "read_file": _read_file,
    "write_file": _write_file,
    "edit_file": _edit_file,
    "list_files": _list_files,
    "search_files": _search_files,
    "web_search": _web_search,
    "fetch_web_page": _fetch_web_page,
    "run_command": _run_command,
    "remember": _remember,
    "rewrite_self_section": _rewrite_self_section,
    "schedule_wake": _schedule_wake,
    "done": _done,
}


def dispatch(ctx: ToolContext, name: str, args: Dict[str, Any]) -> ToolResult:
    if name not in TOOLS:
        raise ToolError(
            f"Unknown tool '{name}'. Available tools: {', '.join(sorted(TOOLS))}"
        )
    return TOOLS[name](ctx, args)