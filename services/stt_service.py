from __future__ import annotations

import json
import logging
import mimetypes
import os
import re
import time
from typing import Any
from uuid import uuid4

from services.admin_metrics import get_admin_metrics_store
from services.shared_ai import (
    SimpleCircuitBreaker,
    SimpleRateGuard,
    configure_gemini_once,
    get_gemini_model,
    safe_extract_text,
    simple_generate_with_retry,
)

logger = logging.getLogger(__name__)

STT_MODEL = os.getenv("STT_MODEL", "models/gemini-2.5-flash")
_API_KEY_OVERRIDE: str | None = None
_MODEL_NAME_OVERRIDE: str | None = None

_RATE_GUARD = SimpleRateGuard(limit=20, seconds=1.0)
_CIRCUIT = SimpleCircuitBreaker(failure_threshold=5, open_seconds=30.0)

_AUDIO_SIZE_LIMIT_BYTES = 3 * 1024 * 1024
_SUPPORTED_MIME_TYPES = {
    "audio/ogg",
    "audio/webm",
    "audio/wav",
    "audio/mpeg",
    "audio/mp4",
    "audio/aac",
    "audio/flac",
}


def speech_to_text(audio_path: str, mime_type: str | None = None) -> str:
    request_id = uuid4().hex
    started = time.perf_counter()
    read_ms = 0.0
    model_ms = 0.0
    retries_used = 0
    audio_size = 0
    resolved_mime = ""

    try:
        _CIRCUIT.check()
        _RATE_GUARD.check()
        configure_gemini_once(_API_KEY_OVERRIDE)

        resolved_mime = _resolve_mime(audio_path, mime_type)
        audio_size = _file_size(audio_path)
        if audio_size > _AUDIO_SIZE_LIMIT_BYTES:
            raise ValueError("FILE_TOO_LARGE")
        if audio_size <= 0:
            _record_final(
                request_id=request_id,
                started=started,
                status="success",
                model_name=_active_model_name(),
                mime_type=resolved_mime,
                audio_size=audio_size,
                read_ms=read_ms,
                model_ms=model_ms,
                retries_used=retries_used,
                error_code=None,
            )
            return ""

        read_started = time.perf_counter()
        with open(audio_path, "rb") as audio_file:
            audio_bytes = audio_file.read()
        read_ms = (time.perf_counter() - read_started) * 1000
        audio_size = len(audio_bytes)
        if not audio_bytes:
            _record_final(
                request_id=request_id,
                started=started,
                status="success",
                model_name=_active_model_name(),
                mime_type=resolved_mime,
                audio_size=audio_size,
                read_ms=read_ms,
                model_ms=model_ms,
                retries_used=retries_used,
                error_code=None,
            )
            return ""

        contents = [
            {
                "role": "user",
                "parts": [
                    {"text": _prompt()},
                    {"inline_data": {"mime_type": resolved_mime, "data": audio_bytes}},
                ],
            }
        ]
        model = get_gemini_model(_active_model_name())
        model_started = time.perf_counter()
        response, retries_used = simple_generate_with_retry(
            model,
            contents,
            generation_config={"temperature": 0, "max_output_tokens": 512},
            timeout=12,
            max_attempts=2,
            backoff_seconds=(0.15, 0.3),
            on_retry=lambda attempt, error: _record_retry(request_id, attempt, error),
        )
        model_ms = (time.perf_counter() - model_started) * 1000
        _CIRCUIT.record_success()

        text_out = safe_extract_text(response)
        if not text_out:
            _record_final(
                request_id=request_id,
                started=started,
                status="success_with_warning",
                model_name=_active_model_name(),
                mime_type=resolved_mime,
                audio_size=audio_size,
                read_ms=read_ms,
                model_ms=model_ms,
                retries_used=retries_used,
                error_code="MODEL_EMPTY_RESPONSE",
            )
            return ""

        transcript = "" if text_out.strip().upper() == "EMPTY" else _sanitize_transcript(text_out)
        _record_final(
            request_id=request_id,
            started=started,
            status="success",
            model_name=_active_model_name(),
            mime_type=resolved_mime,
            audio_size=audio_size,
            read_ms=read_ms,
            model_ms=model_ms,
            retries_used=retries_used,
            error_code=None,
        )
        return transcript

    except Exception as error:
        error_code = str(error)
        if error_code in {"UPSTREAM_FAILED", "UPSTREAM_TIMEOUT", "MODEL_EMPTY_RESPONSE"}:
            _CIRCUIT.record_failure()
        _record_final(
            request_id=request_id,
            started=started,
            status="error",
            model_name=_active_model_name(),
            mime_type=resolved_mime,
            audio_size=audio_size,
            read_ms=read_ms,
            model_ms=model_ms,
            retries_used=retries_used,
            error_code=error_code,
        )
        logger.error("stt_error request_id=%s error=%s", request_id, error_code)
        raise


class STTService:
    def __init__(self, model_name: str, api_key: str | None) -> None:
        global _API_KEY_OVERRIDE, _MODEL_NAME_OVERRIDE
        self._model_name = model_name
        self._api_key = api_key
        if api_key:
            _API_KEY_OVERRIDE = api_key
        if model_name:
            _MODEL_NAME_OVERRIDE = model_name

    def transcribe(self, audio_path: str, mime_type: str | None = None) -> str:
        return speech_to_text(audio_path=audio_path, mime_type=mime_type)


def _prompt() -> str:
    return (
        "Transcribe the full audio exactly as spoken. "
        "Do not translate. Preserve Arabic, English, and brand names. "
        "Do not summarize. Return only transcript text. "
        "If there is no clear speech, return exactly: EMPTY"
    )


def _active_model_name() -> str:
    return _MODEL_NAME_OVERRIDE or STT_MODEL


def _guess_mime(audio_path: str) -> str:
    ext = os.path.splitext(audio_path)[1].lower()
    known = {
        ".ogg": "audio/ogg",
        ".oga": "audio/ogg",
        ".webm": "audio/webm",
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".m4a": "audio/mp4",
        ".mp4": "audio/mp4",
        ".aac": "audio/aac",
        ".flac": "audio/flac",
    }
    if ext in known:
        return known[ext]
    guessed, _ = mimetypes.guess_type(audio_path)
    return guessed or "application/octet-stream"


def _resolve_mime(audio_path: str, mime_type: str | None) -> str:
    candidate = (mime_type or "").strip().lower()
    if not candidate or candidate == "application/octet-stream":
        candidate = _guess_mime(audio_path)
    if candidate not in _SUPPORTED_MIME_TYPES:
        raise ValueError("UNSUPPORTED_MIME")
    return candidate


def _file_size(path: str) -> int:
    try:
        return os.path.getsize(path)
    except Exception as error:
        raise ValueError("BAD_INPUT") from error


def _sanitize_transcript(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text.strip())
    if len(cleaned) < 2:
        return ""
    if not any(ch.isalpha() or ch.isdigit() for ch in cleaned):
        return ""
    return cleaned


def _record_retry(request_id: str, attempt: int, error: Exception) -> None:
    _record_event(
        {
            "event_type": "stt_retry",
            "request_id": request_id,
            "status": "info",
            "attempt": attempt,
            "error_code": str(error),
        }
    )


def _record_final(
    *,
    request_id: str,
    started: float,
    status: str,
    model_name: str,
    mime_type: str,
    audio_size: int,
    read_ms: float,
    model_ms: float,
    retries_used: int,
    error_code: str | None,
) -> None:
    duration_ms = (time.perf_counter() - started) * 1000
    _record_event(
        {
            "event_type": "stt_call",
            "request_id": request_id,
            "status": status,
            "model": model_name,
            "mime_type": mime_type,
            "audio_bytes": audio_size,
            "read_ms": round(read_ms, 1),
            "model_ms": round(model_ms, 1),
            "duration_ms": round(duration_ms, 1),
            "total_ms": round(duration_ms, 1),
            "retries_used": retries_used,
            "error_code": error_code,
            **_CIRCUIT.state(),
        }
    )


def _record_event(event: dict[str, Any]) -> None:
    payload = dict(event)
    payload["service"] = "stt"
    logger.info("%s", json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    get_admin_metrics_store().record_event(payload)


def get_runtime_state() -> dict:
    return {"service": "stt", **_CIRCUIT.state(), **_RATE_GUARD.state()}
