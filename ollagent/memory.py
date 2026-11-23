"""Persistent cross-session memory for Ollagent.

Stores key facts about the user and project in ~/.ollagent_memory.json.
Injected into the system prompt so the agent feels like a continuous
collaborator across sessions.
"""
from __future__ import annotations

import json
import os
import re
from typing import Dict, Optional

_MEMORY_MAX = 50  # maximum stored facts

# Patterns to extract facts from user messages automatically.
# Each entry: (compiled_regex, fact_key, capture_group_index)
_EXTRACT_PATTERNS = [
    (re.compile(r"my name is ([\w][\w\s]{1,30})", re.I), "user_name", 1),
    (re.compile(r"(?:I use|I prefer|my preferred tool is|I like using) ([\w][\w\s.+-]{1,40})", re.I), "preference", 1),
    (re.compile(r"(?:this project|the project)(?: is| name is|:) ([\w][\w\s,.-]{1,50})", re.I), "project", 1),
    (re.compile(r"I(?:'m| am) working on ([\w][\w\s,.-]{1,50})", re.I), "current_task", 1),
    (re.compile(r"I(?:'m| am) (?:a |an )([\w][\w\s]{1,30}?)(?:\.|,|$)", re.I), "user_role", 1),
]


class Memory:
    """Simple key-value fact store persisted to a JSON file."""

    def __init__(self, path: str = "~/.ollagent_memory.json"):
        self._path = os.path.expanduser(path)
        self._facts: Dict[str, str] = {}

    # -- persistence ---------------------------------------------------

    def load(self) -> None:
        """Load facts from disk. Silent if the file is missing or corrupt."""
        try:
            with open(self._path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                self._facts = {str(k): str(v) for k, v in data.items()}
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            self._facts = {}

    def save(self) -> None:
        """Persist facts to disk atomically."""
        tmp = self._path + ".tmp"
        try:
            parent = os.path.dirname(self._path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(self._facts, fh, indent=2, ensure_ascii=False)
            os.replace(tmp, self._path)
        except OSError:
            pass  # non-fatal

    # -- context injection ---------------------------------------------

    def get_context_block(self) -> str:
        """Return a compact string to inject into the system prompt."""
        if not self._facts:
            return ""
        lines = ["MEMORY (facts from previous sessions):"]
        for k, v in list(self._facts.items())[:20]:  # cap at 20 in prompt
            lines.append(f"  - {k}: {v}")
        return "\n".join(lines)

    # -- auto-extraction -----------------------------------------------

    def update_from_conversation(self, messages: list) -> bool:
        """Scan recent user messages for memory-worthy facts.
        Returns True if any new facts were added.
        """
        added = False
        recent = [m for m in messages[-10:] if m.get("role") == "user"]
        for msg in recent:
            content = str(msg.get("content") or "")
            for pattern, key, grp in _EXTRACT_PATTERNS:
                m = pattern.search(content)
                if m:
                    val = m.group(grp).strip().rstrip(".,;")
                    if len(val) >= 3 and val not in self._facts.values():
                        self._facts[key] = val
                        while len(self._facts) > _MEMORY_MAX:
                            oldest = next(iter(self._facts))
                            del self._facts[oldest]
                        added = True
        return added

    # -- manual CRUD ---------------------------------------------------

    def set(self, key: str, value: str) -> None:
        """Manually store a fact."""
        self._facts[str(key)] = str(value)
        while len(self._facts) > _MEMORY_MAX:
            oldest = next(iter(self._facts))
            del self._facts[oldest]

    def forget(self, key: str) -> bool:
        """Remove a fact by key. Returns True if it existed."""
        if key in self._facts:
            del self._facts[key]
            return True
        return False

    def clear(self) -> None:
        """Wipe all stored memory."""
        self._facts.clear()

    def __len__(self) -> int:
        return len(self._facts)

    @property
    def facts(self) -> Dict[str, str]:
        """Read-only copy of stored facts."""
        return dict(self._facts)
