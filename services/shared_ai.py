from __future__ import annotations

import os
import time
from collections import deque
from threading import Lock
from typing import Any

import google.generativeai as genai


_CONFIG_LOCK = Lock()
_CONFIGURED = False
_MODEL_LOCK = Lock()
_MODEL_CACHE: dict[str, genai.GenerativeModel] = {}


def configure_gemini_once(api_key: str | None = None) -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return

    resolved = api_key or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not resolved:
        raise RuntimeError("UPSTREAM_FAILED")

    with _CONFIG_LOCK:
        if not _CONFIGURED:
            genai.configure(api_key=resolved)
            _CONFIGURED = True


def get_gemini_model(model_name: str) -> genai.GenerativeModel:
    with _MODEL_LOCK:
        model = _MODEL_CACHE.get(model_name)
        if model is None:
            model = genai.GenerativeModel(model_name)
            _MODEL_CACHE[model_name] = model
        return model


def safe_extract_text(response: Any) -> str:
    try:
        direct_text = getattr(response, "text", None)
        if isinstance(direct_text, str) and direct_text.strip():
            return direct_text.strip()
    except Exception:
        pass

    try:
        candidates = getattr(response, "candidates", None) or []
        chunks: list[str] = []
        for candidate in candidates:
            content = getattr(candidate, "content", None)
            parts = getattr(content, "parts", None) if content is not None else None
            for part in parts or []:
                value = getattr(part, "text", None)
                if value:
                    chunks.append(str(value))
        return "".join(chunks).strip()
    except Exception:
        return ""


def _is_timeout_error(error: Exception) -> bool:
    text = str(error).lower()
    return "timeout" in text or "deadline" in text or "timed out" in text


def simple_generate_with_retry(
    model: Any,
    contents: Any,
    *,
    generation_config: dict[str, Any] | None = None,
    timeout: int | float = 30,
    max_attempts: int = 2,
    backoff_seconds: tuple[float, ...] = (0.2, 0.5),
    on_retry: Any | None = None,
) -> tuple[Any, int]:
    last_error: Exception | None = None
    attempts = max(1, int(max_attempts))

    for attempt in range(attempts):
        try:
            response = model.generate_content(
                contents,
                generation_config=generation_config or {"temperature": 0},
                request_options={"timeout": timeout},
            )
            return response, attempt
        except Exception as error:
            last_error = error
            if on_retry is not None:
                try:
                    on_retry(attempt + 1, error)
                except Exception:
                    pass
            if attempt == attempts - 1:
                break
            delay = backoff_seconds[min(attempt, len(backoff_seconds) - 1)] if backoff_seconds else 0.2
            time.sleep(delay)

    if last_error and _is_timeout_error(last_error):
        raise RuntimeError("UPSTREAM_TIMEOUT") from last_error
    raise RuntimeError("UPSTREAM_FAILED") from last_error


class SimpleRateGuard:
    def __init__(self, limit: int, seconds: float = 1.0) -> None:
        self.limit = limit
        self.seconds = seconds
        self._window: deque[float] = deque()
        self._lock = Lock()

    def check(self) -> None:
        now = time.monotonic()
        with self._lock:
            while self._window and now - self._window[0] > self.seconds:
                self._window.popleft()
            if len(self._window) >= self.limit:
                raise RuntimeError("RATE_LIMIT_EXCEEDED")
            self._window.append(now)

    def state(self) -> dict[str, int | float]:
        with self._lock:
            return {
                "rate_window_size": len(self._window),
                "rate_limit": self.limit,
                "rate_window_seconds": self.seconds,
            }


class SimpleCircuitBreaker:
    def __init__(self, failure_threshold: int = 5, open_seconds: float = 30.0) -> None:
        self.failure_threshold = failure_threshold
        self.open_seconds = open_seconds
        self._failures = 0
        self._open_until = 0.0
        self._lock = Lock()

    def check(self) -> None:
        if self.is_open():
            raise RuntimeError("SERVICE_TEMPORARILY_UNAVAILABLE")

    def is_open(self) -> bool:
        with self._lock:
            return time.monotonic() < self._open_until

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._open_until = 0.0

    def record_failure(self) -> None:
        now = time.monotonic()
        with self._lock:
            self._failures += 1
            if self._failures >= self.failure_threshold:
                self._open_until = now + self.open_seconds

    def state(self) -> dict[str, int | float | bool]:
        with self._lock:
            return {
                "circuit_open": time.monotonic() < self._open_until,
                "circuit_open_until": self._open_until,
                "failures": self._failures,
            }
