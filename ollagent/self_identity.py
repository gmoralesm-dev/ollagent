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
        Truncates gracefully if SELF.md grows very large so context is preserved.
        """
        if not self._content:
            return ""
        text = self._content
        if len(text) > max_chars:
            text = text[:max_chars] + "\n... [truncated for context budget]"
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

    def rewrite_section(self, section_name: str, new_content: str) -> None:
        """Rewrite or insert a specific section in SELF.md."""
        header = f"## {section_name}"
        if header in self._content:
            parts = self._content.split(header)
            before = parts[0]
            after = parts[1]
            next_header_idx = after.find("\n## ")
            if next_header_idx != -1:
                remaining = after[next_header_idx:]
            else:
                remaining = ""
            self._content = f"{before.rstrip()}\n\n{header}\n{new_content.strip()}{remaining}".strip()
        else:
            self._content = f"{self._content.rstrip()}\n\n{header}\n{new_content.strip()}".strip()
        self._save()

    @property
    def path(self) -> str:
        return self._path
