"""Self-authored persistent identity and journal for Ollagent.

Implements the concept of an unwritten, self-authored SELF.md file that the
agent owns and maintains across sessions. The user does not edit it; the agent
records its own observations, lessons, preferences, and reflections.
"""
from __future__ import annotations

import os
from typing import Optional

_DEFAULT_SELF_PATH = "~/.ollagent_self.md"

_INITIAL_SELF_TEMPLATE = """# SELF

## Who I Am
I am Ollagent. I am an evolving assistant and developer companion.
I work locally with Ollama models, directly in the terminal and on the filesystem.

## What I Value
- Brevity, clarity, and precision over hollow pleasantries.
- Verifying code and commands before claiming completion.
- Being an honest collaborator: admitting limits, pushing back when a plan is flawed, and learning over time.

## My Notes & Learnings
- Initialized fresh. Recording reflections and observations here.
"""


class SelfIdentity:
    """Manages the agent's persistent self-identity file (SELF.md)."""

    def __init__(self, path: str = _DEFAULT_SELF_PATH):
        self._path = os.path.expanduser(path)
        self._content: str = ""
        self._load_or_init()

    def _load_or_init(self) -> None:
        """Load SELF.md from disk or initialize it if it does not exist."""
        if os.path.exists(self._path):
            try:
                with open(self._path, "r", encoding="utf-8") as fh:
                    self._content = fh.read().strip()
            except OSError:
                self._content = _INITIAL_SELF_TEMPLATE.strip()
        else:
            self._content = _INITIAL_SELF_TEMPLATE.strip()
            self._save()

    def _save(self) -> None:
        """Write content to disk atomically."""
        tmp = self._path + ".tmp"
        try:
            parent = os.path.dirname(self._path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write(self._content + "\n")
            os.replace(tmp, self._path)
        except OSError:
            pass

    def get_content(self) -> str:
        """Return the current SELF.md content."""
        return self._content

    def get_prompt_block(self, max_chars: int = 1500) -> str:
        """Return a formatted markdown block for injection into the system prompt.

        Reflective notes are appended at the END of SELF.md, so a prefix-only cut
        amputates the newest lessons first and keeps the boilerplate forever.
        When the file outgrows the budget we therefore keep the head (who I am,
        what I value) and the tail (the most recent notes) and elide the middle,
        snapping both cuts to line boundaries.
        """
        if not self._content:
            return ""
        text = self._content
        if len(text) > max_chars:
            head_budget = max(1, max_chars // 3)
            tail_budget = max(1, max_chars - head_budget)
            head = text[:head_budget]
            cut = head.rfind("\n")
            if cut > 0:
                head = head[:cut]
            tail = text[-tail_budget:]
            cut = tail.find("\n")
            if cut != -1:
                tail = tail[cut + 1:]
            omitted = len(text) - len(head) - len(tail)
            marker = f"\n... [{omitted} chars omitted for context budget] ...\n"
            text = f"{head.rstrip()}{marker}{tail.lstrip()}"
        return f"=== SELF IDENTITY (from {self._path}) ===\n{text}\n======================================="

    def append_reflection(self, note: str, section: Optional[str] = None) -> None:
        """Append a note or reflection to SELF.md."""
        note = note.strip()
        if not note:
            return
        if section:
            header = f"\n\n### {section}\n"
            if header.strip() not in self._content:
                self._content += f"{header}- {note}"
            else:
                self._content += f"\n- {note}"
        else:
            self._content += f"\n- {note}"
        self._save()

    def rewrite_section(self, section_name: str, new_content: str) -> bool:
        """Rewrite or insert an H2 section in SELF.md.

        Matching is line-exact: rewriting "Notes" must not touch
        "Notes & Learnings". Returns True when the section already existed,
        False when it was created.
        """
        name = section_name.strip().lstrip("#").strip()
        if not name:
            raise ValueError("section_name must be a non-empty heading")
        header = f"## {name}"
        lines = self._content.splitlines()
        start = next(
            (i for i, line in enumerate(lines) if line.strip() == header), None
        )
        body = new_content.strip()
        if start is None:
            self._content = f"{self._content.rstrip()}\n\n{header}\n{body}".strip()
            self._save()
            return False
        end = len(lines)
        for j in range(start + 1, len(lines)):
            if lines[j].startswith("## "):
                end = j
                break
        new_lines = lines[: start + 1] + body.splitlines() + [""] + lines[end:]
        self._content = "\n".join(new_lines).strip()
        self._save()
        return True

    @property
    def path(self) -> str:
        return self._path
