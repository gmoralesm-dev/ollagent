"""Lightweight heartbeat / autonomous wake scheduler for Ollagent.

Allows the agent to schedule its own future waking runs with an explicit reason,
or wakes the agent after idle periods without user intervention.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from typing import List, Optional

_DEFAULT_SCHEDULE_PATH = "~/.ollagent_schedules.json"


@dataclass
class ScheduledWake:
    id: str
    wake_at: float
    reason: str
    created_at: float

    def is_due(self) -> bool:
        return time.time() >= self.wake_at


class HeartbeatScheduler:
    """Manages scheduled self-wakes for the agent."""

    def __init__(self, path: str = _DEFAULT_SCHEDULE_PATH):
        self._path = os.path.expanduser(path)
        self._schedules: List[ScheduledWake] = []
        self.load()

    def load(self) -> None:
        if not os.path.exists(self._path):
            self._schedules = []
            return
        try:
            with open(self._path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            self._schedules = [
                ScheduledWake(**item) for item in data if isinstance(item, dict)
            ]
        except (OSError, json.JSONDecodeError, TypeError):
            self._schedules = []

    def save(self) -> None:
        tmp = self._path + ".tmp"
        try:
            parent = os.path.dirname(self._path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump([asdict(s) for s in self._schedules], fh, indent=2)
            os.replace(tmp, self._path)
        except OSError:
            pass

    def schedule(self, seconds: float, reason: str) -> str:
        """Schedule a wake `seconds` from now with `reason`."""
        wake_id = f"wake_{int(time.time())}_{len(self._schedules)+1}"
        wake_at = time.time() + max(1.0, float(seconds))
        item = ScheduledWake(
            id=wake_id,
            wake_at=wake_at,
            reason=reason.strip() or "Autonomous check",
            created_at=time.time(),
        )
        self._schedules.append(item)
        self.save()
        return wake_id

    def pop_due_wake(self) -> Optional[ScheduledWake]:
        """Return and remove the first due schedule, if any."""
        now = time.time()
        for idx, item in enumerate(self._schedules):
            if item.wake_at <= now:
                due = self._schedules.pop(idx)
                self.save()
                return due
        return None

    def time_until_next_wake(self) -> Optional[float]:
        """Return seconds until the next wake, or None if none scheduled."""
        if not self._schedules:
            return None
        now = time.time()
        earliest = min(s.wake_at for s in self._schedules)
        return max(0.0, earliest - now)

    def list_schedules(self) -> List[ScheduledWake]:
        return list(self._schedules)

    def cancel_all(self) -> None:
        self._schedules.clear()
        self.save()
