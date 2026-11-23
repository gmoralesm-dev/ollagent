"""Terminal UI helpers: spinners, status indicators, and styled output."""
from __future__ import annotations

import sys
import threading
import time
from typing import Optional


class Status:
    """Terminal status spinner that displays active operations and finishes with checkmarks."""

    _FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")

    def __init__(self, message: str = "Thinking", enabled: bool = True):
        self.message = message
        self.enabled = enabled and sys.stdout.isatty()
        self.running = False
        self._thread: Optional[threading.Thread] = None
        self._start_time = 0.0

    def start(self) -> "Status":
        if not self.enabled:
            print(f"\033[90m[{self.message}...]\033[0m", flush=True)
            return self
        self.running = True
        self._start_time = time.time()
        self._thread = threading.Thread(target=self._spin, daemon=True)
        self._thread.start()
        return self

    def _spin(self) -> None:
        idx = 0
        while self.running:
            elapsed = time.time() - self._start_time
            frame = self._FRAMES[idx % len(self._FRAMES)]
            sys.stdout.write(f"\r\033[36m{frame}\033[0m \033[90m{self.message} ({elapsed:.1f}s)...\033[0m\033[K")
            sys.stdout.flush()
            idx += 1
            time.sleep(0.08)

    def update(self, message: str) -> None:
        self.message = message

    def stop(self, final_text: str = "", success: bool = True) -> None:
        if not self.running:
            return
        self.running = False
        if self._thread:
            self._thread.join(timeout=0.3)
        elapsed = time.time() - self._start_time
        sys.stdout.write("\r\033[K")
        if final_text:
            icon = "\033[32m✔\033[0m" if success else "\033[31m✖\033[0m"
            print(f"{icon} {final_text} \033[90m({elapsed:.1f}s)\033[0m", flush=True)
        sys.stdout.flush()
