"""Minimal Ollama HTTP client built on the standard library.

We deliberately avoid `requests` / `httpx` so Ollagent installs and runs with
zero third-party dependencies. Only `urllib` and `json` are used.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Generator, List, Mapping, Optional

from .config import Config


class OllamaError(Exception):
    """Raised when the OpenAI-compatible endpoint is missing or malformed."""


class _Response:
    def __init__(self, body: bytes):
        self._body = body

    def json(self) -> Any:
        return json.loads(self._body.decode("utf-8"))


def _post(url: str, payload: Mapping[str, Any], timeout: int = 600) -> _Response:
    """POST JSON to Ollama. Raises OllamaError with a useful message on failure."""
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return _Response(resp.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise OllamaError(f"HTTP {exc.code} from {url}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise OllamaError(
            f"Could not reach Ollama at {url}. Is it running? "
            f"Start it with `ollama start` (or `ollama serve`). "
            f"Underlying error: {exc.reason}"
        ) from exc
    except TimeoutError as exc:
        raise OllamaError(f"Request to {url} timed out.") from exc


def _stream_post(
    url: str, payload: Mapping[str, Any], timeout: int = 600
) -> Generator[dict, None, None]:
    """POST JSON to Ollama with stream=True and yield decoded JSON dicts line-by-line."""
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            while True:
                line = resp.readline()
                if not line:
                    break
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line.decode("utf-8"))
                    except json.JSONDecodeError:
                        pass
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise OllamaError(f"HTTP {exc.code} from {url}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise OllamaError(f"Could not reach Ollama at {url}: {exc.reason}") from exc


class Ollama:
    """Thin wrapper around the Ollama `/api/chat` endpoint."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.base = cfg.ollama_url.rstrip("/")

    # -- server status -------------------------------------------------
    def ping(self) -> bool:
        """Cheap connectivity check. Uses /api/tags (fast, no model load)."""
        try:
            with urllib.request.urlopen(f"{self.base}/api/tags", timeout=10) as resp:
                resp.read()
            return True
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError):
            return False

    def list_models(self) -> List[Mapping[str, Any]]:
        try:
            with urllib.request.urlopen(f"{self.base}/api/tags", timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data.get("models", [])
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError):
            return []

    def running_models(self) -> List[Mapping[str, Any]]:
        """Models currently resident, from /api/ps.

        Each entry carries ``size`` (total footprint) and ``size_vram`` (the
        part living in VRAM), which is how Ollagent knows whether a model is
        actually GPU accelerated. Returns [] when nothing is loaded.
        """
        try:
            with urllib.request.urlopen(f"{self.base}/api/ps", timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return list(data.get("models", []))
        except (urllib.error.URLError, urllib.error.HTTPError,
                TimeoutError, json.JSONDecodeError):
            return []

    def unload_model(self, model: Optional[str] = None) -> bool:
        """Evict a model from VRAM immediately by setting keep_alive to 0."""
        target = model or self.cfg.model
        try:
            req = urllib.request.Request(
                f"{self.base}/api/generate",
                data=json.dumps({"model": target, "keep_alive": 0}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10):
                return True
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError):
            return False

    # -- model interaction ---------------------------------------------
    def capabilities(self) -> List[str]:
        """Ask /api/show what the model supports (e.g. ['tools', 'thinking'])."""
        try:
            req = urllib.request.Request(
                f"{self.base}/api/show",
                data=json.dumps({"model": self.cfg.model}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                return list(json.loads(resp.read().decode("utf-8"))
                            .get("capabilities", []))
        except (urllib.error.URLError, urllib.error.HTTPError,
                TimeoutError, json.JSONDecodeError):
            return []

    def chat(
        self,
        messages: List[Mapping[str, Any]],
        *,
        temperature: float,
        num_ctx: int,
        format_json: bool = True,
        tools: Optional[List[Mapping[str, Any]]] = None,
    ) -> tuple[str, List[Mapping[str, Any]], str, dict]:
        """Send a chat request.

        Returns:
            (content, tool_calls, done_reason, token_usage) — the assistant's
            text reply, any native tool calls the model made, why generation
            stopped ("stop", "length", ...), and a dict with
            ``prompt_tokens`` / ``completion_tokens``.  ``content`` may be
            empty when the stop reason is ``"length"``.
        """
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "stream": False,
            "think": self.cfg.think,
            "options": {
                "temperature": temperature,
                "num_ctx": num_ctx,
            },
        }
        if self.cfg.keep_alive:
            # Keep the model resident (and therefore offloaded) between runs.
            payload["keep_alive"] = self.cfg.keep_alive
        if tools:
            # Native tool calling: Ollama enforces the schema and returns
            # structured message.tool_calls. Mutually exclusive with the
            # JSON-format prompt hack.
            payload["tools"] = tools
        elif format_json:
            # Tells Ollama the response must be valid JSON.
            payload["format"] = "json"
        resp = _post(f"{self.base}/api/chat", payload)
        data = resp.json()
        msg = data.get("message") or {}
        tool_calls = msg.get("tool_calls") or []
        token_usage = {
            "prompt_tokens": int(data.get("prompt_eval_count") or 0),
            "completion_tokens": int(data.get("eval_count") or 0),
        }
        return (
            str(msg.get("content") or ""),
            [tc for tc in tool_calls if isinstance(tc, dict)],
            str(data.get("done_reason") or ""),
            token_usage,
        )

    def chat_stream(
        self,
        messages: List[Mapping[str, Any]],
        *,
        temperature: float,
        num_ctx: int,
        format_json: bool = False,
        tools: Optional[List[Mapping[str, Any]]] = None,
        on_token=None,
    ) -> tuple[str, List[Mapping[str, Any]], str, dict]:
        """Send a streaming chat request.

        Streams tokens as they arrive, calling ``on_token(token)`` for each
        content chunk (or printing to stdout when ``on_token`` is None).

        Returns:
            (full_content, tool_calls, done_reason, token_usage) — same shape
            as :meth:`chat`, assembled from the stream.
        """
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "stream": True,
            "think": self.cfg.think,
            "options": {
                "temperature": temperature,
                "num_ctx": num_ctx,
            },
        }
        if self.cfg.keep_alive:
            payload["keep_alive"] = self.cfg.keep_alive
        if tools:
            payload["tools"] = tools
        elif format_json:
            payload["format"] = "json"

        full_content: str = ""
        tool_calls: List[Mapping[str, Any]] = []
        done_reason: str = ""
        token_usage: dict = {"prompt_tokens": 0, "completion_tokens": 0}

        for chunk in _stream_post(f"{self.base}/api/chat", payload):
            msg = chunk.get("message") or {}
            token = msg.get("content") or ""
            if token:
                full_content += token
                if on_token is not None:
                    on_token(token)
                else:
                    print(token, end="", flush=True)

            if chunk.get("done"):
                done_reason = str(chunk.get("done_reason") or "")
                token_usage = {
                    "prompt_tokens": int(chunk.get("prompt_eval_count") or 0),
                    "completion_tokens": int(chunk.get("eval_count") or 0),
                }
                raw_tcs = msg.get("tool_calls") or []
                tool_calls = [tc for tc in raw_tcs if isinstance(tc, dict)]

        return full_content, tool_calls, done_reason, token_usage

    # -- one-shot generation (used by the GPU benchmark) ----------------
    def generate(
        self,
        prompt: str,
        *,
        model: Optional[str] = None,
        num_ctx: int,
        num_predict: int,
        temperature: float = 0.2,
        keep_alive: Optional[str] = None,
    ) -> Mapping[str, Any]:
        """Raw /api/generate response, including the timing fields.

        Unlike :meth:`chat` this returns the whole payload, because the
        benchmark needs ``load_duration``/``prompt_eval_*``/``eval_*`` to turn
        raw timers into tokens per second.
        """
        payload: dict[str, Any] = {
            "model": model or self.cfg.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_ctx": num_ctx,
                "num_predict": num_predict,
            },
        }
        if keep_alive:
            payload["keep_alive"] = keep_alive
        return _post(f"{self.base}/api/generate", payload).json()
