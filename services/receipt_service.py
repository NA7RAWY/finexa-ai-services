import json
import logging
import mimetypes
import os
import re
import time
from collections import deque
from math import log2
from threading import Lock
from typing import Any
from uuid import uuid4

import google.generativeai as genai

from domain.models import ReceiptData
from services.admin_metrics import get_admin_metrics_store

logger = logging.getLogger(__name__)

_GENAI_CONFIG_LOCK = Lock()
_GENAI_CONFIGURED = False
_MODEL_CACHE_LOCK = Lock()
_MODEL_CACHE: dict[str, genai.GenerativeModel] = {}

_RATE_GUARD_LOCK = Lock()
_RATE_GUARD_WINDOW = deque()
_RATE_GUARD_LIMIT = 10
_RATE_GUARD_SECONDS = 1.0

_CIRCUIT_LOCK = Lock()
_RECEIPT_FAILURES = 0
_CIRCUIT_OPEN_UNTIL = 0.0
_CIRCUIT_FAILURE_THRESHOLD = 5
_CIRCUIT_OPEN_SECONDS = 30.0

MAX_IMAGE_SIZE_BYTES = 5 * 1024 * 1024
_RETRY_DELAYS_SECONDS = (0.2, 0.4)
_MAX_ATTEMPTS = 2
_SUPPORTED_MIME_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "application/pdf",
}

def emit_metric(event: dict) -> None:
    payload = dict(event)
    payload.setdefault("service", "receipt")
    payload.setdefault("ts", time.time())
    logger.info("%s", json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    get_admin_metrics_store().record_event(payload)


def _check_rate_guard() -> None:
    now = time.monotonic()
    with _RATE_GUARD_LOCK:
        while _RATE_GUARD_WINDOW and (now - _RATE_GUARD_WINDOW[0]) > _RATE_GUARD_SECONDS:
            _RATE_GUARD_WINDOW.popleft()
        if len(_RATE_GUARD_WINDOW) >= _RATE_GUARD_LIMIT:
            raise RuntimeError("RATE_LIMIT_EXCEEDED")
        _RATE_GUARD_WINDOW.append(now)


def _is_circuit_open() -> bool:
    now = time.monotonic()
    with _CIRCUIT_LOCK:
        return now < _CIRCUIT_OPEN_UNTIL


def _record_upstream_failure() -> None:
    global _RECEIPT_FAILURES, _CIRCUIT_OPEN_UNTIL
    now = time.monotonic()
    with _CIRCUIT_LOCK:
        _RECEIPT_FAILURES += 1
        if _RECEIPT_FAILURES >= _CIRCUIT_FAILURE_THRESHOLD:
            _CIRCUIT_OPEN_UNTIL = now + _CIRCUIT_OPEN_SECONDS


def _record_upstream_success() -> None:
    global _RECEIPT_FAILURES, _CIRCUIT_OPEN_UNTIL
    with _CIRCUIT_LOCK:
        _RECEIPT_FAILURES = 0
        _CIRCUIT_OPEN_UNTIL = 0.0


def _guess_mime(image_path: str) -> str:
    guessed, _ = mimetypes.guess_type(image_path)
    return guessed or "application/octet-stream"


def _resolve_mime(image_path: str, mime_type: str | None) -> str:
    candidate = (mime_type or "").strip().lower()
    if not candidate or candidate == "application/octet-stream":
        candidate = _guess_mime(image_path)
    if candidate not in _SUPPORTED_MIME_TYPES:
        raise ValueError("UNSUPPORTED_MIME")
    return candidate


class ReceiptService:
    def __init__(self, model_name: str | None = None, api_key: str | None = None) -> None:
        primary = model_name or os.getenv("VISION_MODEL", "models/gemini-2.5-flash-lite")
        self._model_name = primary
        self._api_key = api_key
        self._fallback_model_name = os.getenv("VISION_MODEL_FALLBACK", "models/gemini-2.5-flash")
        self._configured = False

    def extract_receipt(
        self,
        image_path: str,
        mime_type: str | None = None,
    ) -> ReceiptData:
        request_id = uuid4().hex
        t0 = time.perf_counter()
        read_ms = 0.0
        model_ms = 0.0
        json_parse_ms = 0.0
        post_process_ms = 0.0
        retries_used = 0
        fallback_used = False
        image_size_bytes = 0
        error_code: str | None = None
        status = "error"
        circuit_open = _is_circuit_open()
        used_model_name = self._model_name
        result: ReceiptData | None = None

        try:
            if circuit_open:
                raise RuntimeError("SERVICE_TEMPORARILY_UNAVAILABLE")

            _check_rate_guard()
            self._configure_once()

            effective_mime = _resolve_mime(image_path, mime_type)
            try:
                image_size_bytes = os.path.getsize(image_path)
            except Exception as error:
                raise ValueError("BAD_INPUT") from error
            if image_size_bytes <= 0:
                raise ValueError("BAD_INPUT")
            if image_size_bytes > MAX_IMAGE_SIZE_BYTES:
                raise ValueError("FILE_TOO_LARGE")

            t_read = time.perf_counter()
            with open(image_path, "rb") as image_file:
                image_bytes = image_file.read()
            read_ms = (time.perf_counter() - t_read) * 1000
            image_size_bytes = len(image_bytes)
            self._validate_image_bytes(image_bytes, effective_mime)

            contents = [
                {
                    "role": "user",
                    "parts": [
                        {"text": self._prompt()},
                        {
                            "inline_data": {
                                "mime_type": effective_mime,
                                "data": image_bytes,
                            }
                        },
                    ],
                }
            ]

            model, used_model_name = self._get_model(request_id=request_id)
            t_model = time.perf_counter()
            response, retries_used = self._generate_with_retry(
                model=model,
                contents=contents,
                request_id=request_id,
            )
            model_ms = (time.perf_counter() - t_model) * 1000
            _record_upstream_success()

            text = self._safe_get_text(response)
            if not text:
                raise RuntimeError("MODEL_EMPTY_RESPONSE")
            if len(text) > 20000:
                logger.warning("receipt_model_output_too_large request_id=%s length=%s", request_id, len(text))
                raise RuntimeError("UPSTREAM_FAILED")

            t_json = time.perf_counter()
            payload = self._extract_json(text)
            json_parse_ms = (time.perf_counter() - t_json) * 1000

            t_post = time.perf_counter()
            result = self._build_receipt_data(payload)
            result = self._post_process_receipt_date(result, text, payload)
            post_process_ms = (time.perf_counter() - t_post) * 1000

            status = "success"
            return result

        except Exception as error:
            error_code = str(error)
            logger.error("receipt_error request_id=%s error=%s retries_used=%s", request_id, error_code, retries_used)
            raise
        finally:
            total_ms = (time.perf_counter() - t0) * 1000
            logger.info(
                "receipt_timing request_id=%s model=%s image_bytes=%s read_ms=%.1f model_ms=%.1f json_parse_ms=%.1f post_process_ms=%.1f total_ms=%.1f retries_used=%s",
                request_id,
                used_model_name,
                image_size_bytes,
                read_ms,
                model_ms,
                json_parse_ms,
                post_process_ms,
                total_ms,
                retries_used,
            )
            emit_metric(
                {
                    "event_type": "receipt_call",
                    "request_id": request_id,
                    "status": status,
                    "model": used_model_name,
                    "duration_ms": round(total_ms, 1),
                    "image_size_bytes": image_size_bytes,
                    "read_ms": round(read_ms, 1),
                    "model_ms": round(model_ms, 1),
                    "json_parse_ms": round(json_parse_ms, 1),
                    "post_process_ms": round(post_process_ms, 1),
                    "retries_used": retries_used,
                    "fallback_used": fallback_used,
                    "needs_review": result.needs_review if status == "success" and result else True,
                    "error_code": error_code,
                    "circuit_open": circuit_open,
                }
            )

    def _configure_once(self) -> None:
        global _GENAI_CONFIGURED
        if self._configured:
            return

        api_key = self._api_key or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("UPSTREAM_FAILED")

        with _GENAI_CONFIG_LOCK:
            if not _GENAI_CONFIGURED:
                genai.configure(api_key=api_key)
                _GENAI_CONFIGURED = True
        self._configured = True

    def _get_model(self, request_id: str) -> tuple[genai.GenerativeModel, str]:
        with _MODEL_CACHE_LOCK:
            model = _MODEL_CACHE.get(self._model_name)
            if model is not None:
                return model, self._model_name

        try:
            model = genai.GenerativeModel(self._model_name)
            with _MODEL_CACHE_LOCK:
                _MODEL_CACHE[self._model_name] = model
            return model, self._model_name
        except Exception:
            fallback = self._fallback_model_name
            if not fallback or fallback == self._model_name:
                raise RuntimeError("UPSTREAM_FAILED")
            logger.warning("receipt_fallback_model request_id=%s from=%s to=%s", request_id, self._model_name, fallback)
            with _MODEL_CACHE_LOCK:
                fallback_model = _MODEL_CACHE.get(fallback)
                if fallback_model is None:
                    fallback_model = genai.GenerativeModel(fallback)
                    _MODEL_CACHE[fallback] = fallback_model
            return fallback_model, fallback

    @staticmethod
    def _generate_with_retry(model: Any, contents: list[dict[str, Any]], request_id: str) -> tuple[Any, int]:
        last_error: Exception | None = None
        for attempt in range(_MAX_ATTEMPTS):
            try:
                response = model.generate_content(
                    contents,
                    generation_config={"temperature": 0, "max_output_tokens": 450},
                    request_options={"timeout": 15},
                )
                return response, attempt
            except Exception as error:
                last_error = error
                logger.warning(
                    "receipt_retry request_id=%s attempt=%s error=%s",
                    request_id,
                    attempt + 1,
                    str(error),
                )
                if attempt == _MAX_ATTEMPTS - 1:
                    _record_upstream_failure()
                    if "timeout" in str(error).lower():
                        raise RuntimeError("UPSTREAM_TIMEOUT") from error
                    break
                time.sleep(_RETRY_DELAYS_SECONDS[attempt])
        raise RuntimeError("UPSTREAM_FAILED") from last_error

    @staticmethod
    def _safe_get_text(response: Any) -> str:
        try:
            cands = getattr(response, "candidates", None) or []
            if not cands:
                return ""

            content = getattr(cands[0], "content", None)
            if not content:
                return ""

            parts = getattr(content, "parts", None) or []
            return "".join((getattr(part, "text", "") or "") for part in parts).strip()
        except Exception:
            return ""

    @staticmethod
    def _extract_json(text: str) -> dict[str, Any]:
        cleaned = re.sub(r"```json|```", "", text or "").strip()
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if not match:
            raise RuntimeError("MODEL_INVALID_JSON")
        try:
            parsed = json.loads(match.group(0))
        except Exception as error:
            raise RuntimeError("MODEL_INVALID_JSON") from error
        if not isinstance(parsed, dict):
            raise RuntimeError("MODEL_INVALID_JSON")
        return parsed

    @classmethod
    def _build_receipt_data(cls, payload: dict[str, Any]) -> ReceiptData:
        merchant = cls._as_optional_str(payload.get("merchant"))
        total = cls._as_optional_float(payload.get("total"))
        if total is not None and total <= 0:
            total = None

        currency = cls._normalize_currency(payload.get("currency"))
        issued_at = cls._normalize_date(payload.get("date"))
        item = cls._build_item_label(merchant)

        total_confidence = cls._clamp_confidence(payload.get("totalConfidence"))
        if total is None:
            total_confidence = 0.0
        elif total_confidence <= 0:
            total_confidence = 0.45

        needs_review = total is None or total_confidence < 0.6

        return ReceiptData(
            merchant=merchant,
            total=total,
            currency=currency,
            issued_at=issued_at,
            category_name="Receipt",
            item=item,
            needs_review=needs_review,
            total_confidence=round(total_confidence, 2),
        )

    @classmethod
    def _post_process_receipt_date(
        cls,
        result: ReceiptData,
        model_text: str,
        payload: dict[str, Any] | None = None,
    ) -> ReceiptData:
        date_text = ""
        if payload:
            date_text = cls._as_optional_str(payload.get("dateText")) or ""
        corrected_date = cls._extract_authoritative_date(f"{date_text}\n{model_text}")

        if corrected_date:
            result.issued_at = corrected_date

        return result

    @staticmethod
    def _extract_authoritative_date(text: str) -> str | None:
        text = ReceiptService._normalize_digits(text or "")

        patterns = [
            r"\bDate\s*:\s*([0-3]?\d)[/-]([01]?\d)[/-](\d{2,4})\s+([01]?\d|2[0-3]):(\d{2})(?::\d{2})?\b",
            r"\b([0-3]?\d)[/-]([01]?\d)[/-](\d{2,4})\s+([01]?\d|2[0-3]):(\d{2})(?::\d{2})?\b",
            r"\b([0-3]?\d)[/-]([01]?\d)[/-](\d{2,4})(?:[^\d]{1,60})([01]?\d|2[0-3]):(\d{2})(?::\d{2})?\b",
        ]

        for pattern in patterns:
            m = re.search(pattern, text, flags=re.IGNORECASE)
            if not m:
                continue

            day = int(m.group(1))
            month = int(m.group(2))
            year = int(m.group(3))
            hour = int(m.group(4))
            minute = int(m.group(5))

            if year < 100:
                year += 2000

            if ReceiptService._valid_date_parts(year, month, day):
                return f"{year:04d}-{month:02d}-{day:02d}T{hour:02d}:{minute:02d}:00"

        return None

    @staticmethod
    def _build_item_label(merchant: str | None) -> str:
        if not merchant:
            return "Receipt Scan"
        return f"Receipt from {merchant}"

    @staticmethod
    def _as_optional_str(value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            value = str(value)
        value = re.sub(r"\s+", " ", value).strip()
        if not value or value.lower() in {"null", "none", "n/a", "unknown"}:
            return None
        return value

    @staticmethod
    def _as_optional_float(value: Any) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            return float(value)
        text = ReceiptService._normalize_digits(str(value))
        text = text.strip()
        if not text:
            return None
        text = re.sub(r"[^\d,.\-]", "", text)
        if not text:
            return None
        if "," in text and "." in text:
            text = text.replace(",", "")
        elif "," in text:
            text = text.replace(",", ".")
        try:
            return float(text)
        except Exception:
            return None

    @staticmethod
    def _clamp_confidence(value: Any) -> float:
        parsed = ReceiptService._as_optional_float(value)
        if parsed is None:
            return 0.0
        return max(0.0, min(1.0, parsed))

    @staticmethod
    def _normalize_date(value: Any) -> str | None:
        text = ReceiptService._as_optional_str(value)
        if not text:
            return None

        text = ReceiptService._normalize_digits(text).strip()

        # Already normalized full datetime: YYYY-MM-DDTHH:mm:ss
        m = re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})[T\s]+([01]?\d|2[0-3]):(\d{2})(?::\d{2})?\b", text)
        if m:
            year = int(m.group(1))
            month = int(m.group(2))
            day = int(m.group(3))
            hour = int(m.group(4))
            minute = int(m.group(5))
            if ReceiptService._valid_date_parts(year, month, day):
                return f"{year:04d}-{month:02d}-{day:02d}T{hour:02d}:{minute:02d}:00"

        # Date + time + AM/PM, example: 07/06/2024 05:41 PM
        m = re.search(
            r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\s+([1-9]|1[0-2])(?::(\d{2}))?(?::\d{2})?\s*(am|pm|a\.m\.|p\.m\.)\b",
            text,
            flags=re.IGNORECASE,
        )
        if m:
            day = int(m.group(1))
            month = int(m.group(2))
            year = int(m.group(3))
            if year < 100:
                year += 2000
            hour = int(m.group(4))
            minute = int(m.group(5) or 0)
            marker = m.group(6).lower()
            if marker in {"pm", "p.m."} and hour != 12:
                hour += 12
            elif marker in {"am", "a.m."} and hour == 12:
                hour = 0
            if ReceiptService._valid_date_parts(year, month, day) and 0 <= minute <= 59:
                return f"{year:04d}-{month:02d}-{day:02d}T{hour:02d}:{minute:02d}:00"

        # Date + 24h time, example: 30/05/2024 13:43:02
        m = re.search(
            r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\s+([01]?\d|2[0-3]):(\d{2})(?::\d{2})?\b",
            text,
        )
        if m:
            day = int(m.group(1))
            month = int(m.group(2))
            year = int(m.group(3))
            if year < 100:
                year += 2000
            hour = int(m.group(4))
            minute = int(m.group(5))
            if ReceiptService._valid_date_parts(year, month, day):
                return f"{year:04d}-{month:02d}-{day:02d}T{hour:02d}:{minute:02d}:00"

        # ISO date only: YYYY-MM-DD
        m = re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", text)
        if m:
            year = int(m.group(1))
            month = int(m.group(2))
            day = int(m.group(3))
            if ReceiptService._valid_date_parts(year, month, day):
                return f"{year:04d}-{month:02d}-{day:02d}T00:00:00"

        # Date only: DD/MM/YYYY or DD-MM-YYYY
        m = re.search(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\b", text)
        if m:
            day = int(m.group(1))
            month = int(m.group(2))
            year = int(m.group(3))
            if year < 100:
                year += 2000
            if ReceiptService._valid_date_parts(year, month, day):
                return f"{year:04d}-{month:02d}-{day:02d}T00:00:00"

        return None


    @staticmethod
    def _valid_date_parts(year: int, month: int, day: int) -> bool:
        return 2010 <= year <= 2100 and 1 <= month <= 12 and 1 <= day <= 31

    @staticmethod
    def _normalize_currency(value: Any) -> str:
        text = ReceiptService._as_optional_str(value)
        if not text:
            return "EGP"
        normalized = text.upper().replace(" ", "")
        aliases = {
            "LE": "EGP",
            "L.E": "EGP",
            "E£": "EGP",
            "£E": "EGP",
            "$": "USD",
            "€": "EUR",
            "£": "GBP",
            "﷼": "SAR",
            "KD": "KWD",
            "DH": "AED",
            "DHS": "AED",
            "QR": "QAR",
            "BD": "BHD",
            "RO": "OMR",
            "TL": "TRY",
            "RS": "INR",
            "JPY¥": "JPY",
            "RMB": "CNY",
            "YUAN": "CNY",
            "د.ك": "KWD",
            "دك": "KWD",
            "ر.س": "SAR",
            "ر.ق": "QAR",
            "ر.ع": "OMR",
            "د.إ": "AED",
            "ج.م": "EGP",
            "جنيه": "EGP",
            "دولار": "USD",
            "يورو": "EUR",
            "ريال": "SAR",
            "دينار": "KWD",
        }
        normalized = aliases.get(normalized, normalized)
        allowed = {
            "EGP",
            "USD",
            "EUR",
            "SAR",
            "KWD",
            "AED",
            "QAR",
            "BHD",
            "OMR",
            "JOD",
            "GBP",
            "TRY",
            "INR",
            "PKR",
            "CNY",
            "JPY",
            "RUB",
            "CAD",
            "AUD",
            "CHF",
        }
        return normalized if normalized in allowed else "EGP"

    @staticmethod
    def _normalize_digits(text: str) -> str:
        translation = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
        return (text or "").translate(translation)

    @staticmethod
    def _prompt() -> str:
        return f"""
You are a strict, production-grade OCR extractor for expense transactions.

Return JSON only. No markdown. No explanation. No extra keys.

Schema:
{{
  "merchant": null,
  "total": null,
  "currency": "EGP",
  "date": null,
  "dateText": null,
  "categoryName": "Receipt",
  "item": "Receipt Scan",
  "needsReview": true,
  "totalConfidence": 0.0
}}

Rules:
- Extract only transaction-level fields. Do not extract products, items, item names, quantities, unit prices, or line totals.
- total must be the final payable amount.
- Prefer final payable lines: NET TOTAL, GRAND TOTAL, TOTAL, AMOUNT DUE, AMOUNT PAYABLE, BALANCE DUE.
- Arabic final total keywords: الإجمالي، الاجمالي، المجموع، المطلوب، الصافي، المدفوع.
- Exclude subtotal, tax, VAT, discount, delivery, service charge, change, item count, product count.
- If multiple total-like values exist, choose the last valid final payable total near the bottom of the receipt.
- currency should be ISO code. Default to EGP when unclear.
- date must be a full datetime string when visible: YYYY-MM-DDTHH:mm:00.
- dateText must be the exact visible raw receipt date/time text before conversion, including nearby date/time labels when present.
- Be very careful with dates. If receipt shows DD/MM/YY, treat it as day/month/year, convert YY to 20YY, and never swap day and year. Example: 15/02/26 3:05 -> 2026-02-15T03:05:00.
- If date and time are on adjacent lines with labels between them, still combine them. Example: 15/02/26 التاريخ then 3:05 الوقت -> 2026-02-15T03:05:00.
- When the receipt footer has a Date line, use that exact visible date and year. Example: Date:13/04/2026 22:28:28 -> 2026-04-13T22:28:00.
- If receipt has both date and time, include both in date.
- Example: 30/05/2024 13:43:02 -> 2024-05-30T13:43:00.
- Example: 07/06/2024 05:41 PM -> 2024-06-07T17:41:00.
- If only date exists, return YYYY-MM-DDT00:00:00.
- If no date exists, return null for date and dateText.
- Do not return separate time or occurredAt fields.
- categoryName must always be exactly "Receipt".
- item is a transaction display label, not a product name.
- item must be "Receipt from {{merchant}}" when merchant is clearly extracted.
- item must be "Receipt Scan" when merchant is missing or unclear.
- totalConfidence should be high only when a strong final total keyword is visible near the selected amount.
- totalConfidence should be low if total is missing or inferred weakly.
- needsReview must be true if total is missing or totalConfidence < 0.6.
- If the image is not a receipt, return the schema with null merchant, null total, EGP currency, null date, "Receipt" categoryName, "Receipt Scan" item, true needsReview, and 0.0 totalConfidence.
""".strip()

    @staticmethod
    def _validate_image_bytes(image_bytes: bytes, mime_type: str) -> None:
        image_size_bytes = len(image_bytes)
        if image_size_bytes <= 0:
            raise ValueError("BAD_INPUT")

        width, height = ReceiptService._extract_dimensions(image_bytes, mime_type)
        if (
            width is not None
            and height is not None
            and min(width, height) <= 220
            and abs(width - height) <= 24
            and image_size_bytes < 40 * 1024
        ):
            raise ValueError("INVALID_RECEIPT_IMAGE")
        if image_bytes.count(b"\x00") / image_size_bytes > 0.6:
            raise ValueError("INVALID_RECEIPT_IMAGE")
        if ReceiptService._is_low_information_image(image_bytes):
            raise ValueError("INVALID_RECEIPT_IMAGE")

    @staticmethod
    def _is_low_information_image(image_bytes: bytes) -> bool:
        total = len(image_bytes)
        if total == 0:
            return True

        counts = [0] * 256
        for b in image_bytes:
            counts[b] += 1

        unique_values = sum(1 for c in counts if c > 0)
        unique_ratio = unique_values / 256.0
        zero_ratio = counts[0] / total
        ff_ratio = counts[255] / total
        dominant_ratio = max(counts) / total

        entropy = 0.0
        for c in counts:
            if c == 0:
                continue
            p = c / total
            entropy -= p * log2(p)

        if entropy < 4.0 and (unique_ratio < 0.20 or zero_ratio > 0.35 or ff_ratio > 0.35):
            return True
        if total < 20 * 1024 and dominant_ratio > 0.25 and entropy < 4.5 and unique_ratio < 0.35:
            return True
        if total < 40 * 1024 and dominant_ratio > 0.10 and entropy < 5.5 and unique_ratio < 0.55:
            return True
        if zero_ratio > 0.55 or ff_ratio > 0.55:
            return True

        return False

    @staticmethod
    def _extract_dimensions(image_bytes: bytes, mime_type: str) -> tuple[int | None, int | None]:
        try:
            if mime_type in ("image/png",):
                if len(image_bytes) < 24 or image_bytes[:8] != b"\x89PNG\r\n\x1a\n":
                    return None, None
                width = int.from_bytes(image_bytes[16:20], "big")
                height = int.from_bytes(image_bytes[20:24], "big")
                return width, height

            if mime_type in ("image/jpeg", "image/jpg"):
                data = image_bytes
                if len(data) < 4 or data[0] != 0xFF or data[1] != 0xD8:
                    return None, None
                i = 2
                while i + 9 < len(data):
                    if data[i] != 0xFF:
                        i += 1
                        continue
                    marker = data[i + 1]
                    if marker in (0xC0, 0xC1, 0xC2, 0xC3):
                        block_len = int.from_bytes(data[i + 2 : i + 4], "big")
                        if block_len < 7 or i + 9 >= len(data):
                            return None, None
                        height = int.from_bytes(data[i + 5 : i + 7], "big")
                        width = int.from_bytes(data[i + 7 : i + 9], "big")
                        return width, height
                    if i + 4 >= len(data):
                        return None, None
                    block_len = int.from_bytes(data[i + 2 : i + 4], "big")
                    if block_len < 2:
                        return None, None
                    i += 2 + block_len
                return None, None
        except Exception:
            return None, None
        return None, None


def get_runtime_state() -> dict:
    with _RATE_GUARD_LOCK:
        rate_window_size = len(_RATE_GUARD_WINDOW)
    with _CIRCUIT_LOCK:
        failures = _RECEIPT_FAILURES
        circuit_open_until = _CIRCUIT_OPEN_UNTIL
    return {
        "service": "receipt",
        "circuit_open": _is_circuit_open(),
        "circuit_open_until": circuit_open_until,
        "failures": failures,
        "rate_window_size": rate_window_size,
        "rate_limit": _RATE_GUARD_LIMIT,
    }
