import os
import logging
import tempfile
import uuid
from dataclasses import dataclass
from typing import Any, Literal

from fastapi import APIRouter, Depends, File, Header, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from domain.models import ChatMessage, ReceiptData, Transaction
from services.admin_metrics import get_admin_metrics_store
from services.chat_service import ChatService, get_runtime_state as get_chat_runtime_state
from services.parser_service import ParserService, get_runtime_state as get_parser_runtime_state
from services.receipt_service import ReceiptService, get_runtime_state as get_receipt_runtime_state
from services.stt_service import STTService, get_runtime_state as get_stt_runtime_state


logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ServiceContainer:
    stt_service: STTService
    parser_service: ParserService
    receipt_service: ReceiptService
    chat_service: ChatService


class TextInput(BaseModel):
    text: str = Field(default="", min_length=0)
    available_categories: list[str] | None = None


class VoiceToTextResponse(BaseModel):
    text: str


class TransactionResponse(BaseModel):
    amount: float | None
    currency: str
    item: str | None = None
    merchant: str | None
    category: str | None
    transaction_type: str | None
    date: str | None


class TransactionsResponse(BaseModel):
    transactions: list[TransactionResponse]


class ChatRequest(BaseModel):
    message: str = Field(default="", min_length=0)
    summary: str | None = None
    history: list["ChatHistoryItem"] = Field(default_factory=list)
    generate_summary: bool = False


class ChatHistoryItem(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str = Field(default="", min_length=0)
    created_at: str | None = None


class ChatResponsePayload(BaseModel):
    message: str
    summary: str | None
    summary_updated: bool
    transactions: list[dict[str, Any]] = Field(default_factory=list)


class ReceiptResponse(BaseModel):
    merchant: str | None
    total: float | None
    currency: str
    date: str | None
    categoryName: str
    item: str
    needsReview: bool
    totalConfidence: float


class AdminSummaryResponse(BaseModel):
    service: str
    time_range_minutes: int
    total: int
    success: int
    errors: int
    avg_duration_ms: float
    p95_duration_ms: float


class AdminEventsResponse(BaseModel):
    events: list[dict]


class RuntimeStateResponse(BaseModel):
    service: dict


STT_MAX_UPLOAD_BYTES = 3 * 1024 * 1024
RECEIPT_MAX_UPLOAD_BYTES = 5 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 1024 * 1024
RECEIPT_ALLOWED_MIME_TYPES = {"image/jpeg", "image/png", "image/webp", "application/pdf"}

_ERROR_MAP: dict[str, tuple[int, str, str]] = {
    "BAD_INPUT": (400, "BAD_INPUT", "Invalid input."),
    "MESSAGE_TOO_LONG": (400, "MESSAGE_TOO_LONG", "Message is too long."),
    "INVALID_RECEIPT_IMAGE": (400, "INVALID_RECEIPT_IMAGE", "Image does not look like a valid receipt."),
    "NO_NUMBERS_DETECTED": (400, "NO_NUMBERS_DETECTED", "No numeric values detected in the image."),
    "NOT_A_RECEIPT": (400, "NOT_A_RECEIPT", "Uploaded image does not appear to be a receipt."),
    "IMAGE_TOO_DARK": (400, "IMAGE_TOO_DARK", "Image quality is too dark to process."),
    "MODEL_EMPTY_RESPONSE": (502, "MODEL_EMPTY_RESPONSE", "Model returned an empty response."),
    "MODEL_INVALID_JSON": (502, "MODEL_INVALID_JSON", "Model returned invalid JSON."),
    "FILE_TOO_LARGE": (413, "FILE_TOO_LARGE", "Uploaded file is too large."),
    "UNSUPPORTED_MIME": (415, "UNSUPPORTED_MIME", "Unsupported file type."),
    "RATE_LIMIT_EXCEEDED": (429, "RATE_LIMIT_EXCEEDED", "Too many requests. Please try again shortly."),
    "SERVICE_TEMPORARILY_UNAVAILABLE": (
        503,
        "SERVICE_TEMPORARILY_UNAVAILABLE",
        "Service temporarily unavailable.",
    ),
    "UPSTREAM_TIMEOUT": (504, "UPSTREAM_TIMEOUT", "Upstream service timed out."),
    "UPSTREAM_FAILED": (502, "UPSTREAM_FAILED", "Upstream service failed."),
    "UNAUTHORIZED": (401, "UNAUTHORIZED", "Unauthorized."),
}

_DEFAULT_ERROR: tuple[int, str, str] = (500, "INTERNAL_ERROR", "Unexpected server error.")


class AppError(Exception):
    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


def create_router(services: ServiceContainer) -> APIRouter:
    router = APIRouter()

    @router.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @router.post("/voice-to-text", response_model=VoiceToTextResponse)
    async def voice_to_text(request: Request, file: UploadFile = File(...)) -> VoiceToTextResponse:
        request_id = _request_id()
        logger.info("[%s] voice_to_text started", request_id)
        temp_path = _make_temp_path(file.filename, file.content_type)
        try:
            written = await _save_upload_limited(
                file=file,
                temp_path=temp_path,
                max_bytes=STT_MAX_UPLOAD_BYTES,
            )
            if written <= 0:
                raise HTTPException(
                    status_code=400,
                    detail=_error_envelope(
                        code="BAD_INPUT",
                        message="Audio too short or empty.",
                        request_id=request_id,
                    ),
                )

            if _is_too_small_file(temp_path):
                raise HTTPException(
                    status_code=400,
                    detail=_error_envelope(
                        code="BAD_INPUT",
                        message="Audio too short or empty.",
                        request_id=request_id,
                    ),
                )

            text = services.stt_service.transcribe(temp_path, mime_type=file.content_type)
            logger.info("[%s] SUCCESS", request_id)
            return VoiceToTextResponse(text=text)
        except HTTPException as error:
            _log_http_error(request_id, error)
            raise
        except Exception as error:
            status_code, code, message = _service_error_to_http(error)
            logger.error("[%s] ERROR: %s", request_id, code)
            raise HTTPException(
                status_code=status_code,
                detail=_error_envelope(code=code, message=message, request_id=request_id),
            ) from error
        finally:
            await file.close()
            _cleanup_file(temp_path)

    @router.post("/parse-transaction", response_model=TransactionsResponse)
    def parse_transaction(request: Request, dto: TextInput) -> TransactionsResponse:
        request_id = _request_id()
        logger.info("[%s] parse_transaction started", request_id)
        text = (dto.text or "").strip()
        if not text:
            logger.error("[%s] ERROR: BAD_INPUT", request_id)
            raise HTTPException(
                status_code=400,
                detail=_error_envelope(
                    code="BAD_INPUT",
                    message="No speech/text detected.",
                    request_id=request_id,
                ),
            )

        try:
            parsed = services.parser_service.parse_transaction(
                text,
                available_categories=dto.available_categories,
            )
            txs = parsed.get("transactions", [])
            logger.info("[%s] SUCCESS", request_id)
            return TransactionsResponse(transactions=[_to_transaction_response(tx) for tx in txs])
        except Exception as error:
            status_code, code, message = _service_error_to_http(error)
            logger.error("[%s] ERROR: %s", request_id, code)
            raise HTTPException(
                status_code=status_code,
                detail=_error_envelope(code=code, message=message, request_id=request_id),
            ) from error

    @router.post("/receipt-ocr", response_model=ReceiptResponse)
    async def receipt_ocr(
        request: Request,
        file: UploadFile = File(...),
    ) -> ReceiptResponse:
        request_id = _request_id()
        logger.info("[%s] receipt_ocr started", request_id)
        _validate_receipt_mime_or_raise(file.content_type, request_id)
        temp_path = _make_temp_path(file.filename, file.content_type)
        try:
            written = await _save_upload_limited(
                file=file,
                temp_path=temp_path,
                max_bytes=RECEIPT_MAX_UPLOAD_BYTES,
            )
            if written <= 0:
                raise HTTPException(
                    status_code=400,
                    detail=_error_envelope(
                        code="BAD_INPUT",
                        message="File is empty.",
                        request_id=request_id,
                    ),
                )

            receipt = services.receipt_service.extract_receipt(temp_path, mime_type=file.content_type)
            logger.info("[%s] SUCCESS", request_id)
            return _to_receipt_response(receipt)
        except HTTPException as error:
            _log_http_error(request_id, error)
            raise
        except Exception as error:
            status_code, code, message = _service_error_to_http(error)
            logger.error("[%s] ERROR: %s", request_id, code)
            raise HTTPException(
                status_code=status_code,
                detail=_error_envelope(code=code, message=message, request_id=request_id),
            ) from error
        finally:
            await file.close()
            _cleanup_file(temp_path)

    @router.post("/chat", response_model=ChatResponsePayload)
    def chat(request: Request, dto: ChatRequest) -> ChatResponsePayload:
        request_id = _request_id()
        logger.info("[%s] chat started", request_id)
        message = dto.message.strip()
        if not message:
            logger.error("[%s] ERROR: BAD_INPUT", request_id)
            raise HTTPException(
                status_code=400,
                detail=_error_envelope(
                    code="BAD_INPUT",
                    message="Message is required.",
                    request_id=request_id,
                ),
            )
        history_items = _to_chat_history(dto.history)[-50:]

        try:
            reply = services.chat_service.reply(
                message=message,
                summary=dto.summary,
                history=history_items or None,
                generate_summary=dto.generate_summary,
            )
            logger.info("[%s] SUCCESS", request_id)
            return ChatResponsePayload(
                message=reply.message,
                summary=reply.summary,
                summary_updated=reply.summary_updated,
                transactions=reply.transactions or [],
            )
        except Exception as error:
            status_code, code, safe_message = _service_error_to_http(error)
            logger.error("[%s] ERROR: %s", request_id, code)
            raise HTTPException(
                status_code=status_code,
                detail=_error_envelope(code=code, message=safe_message, request_id=request_id),
            ) from error

    @router.get("/admin/metrics/recent", response_model=AdminEventsResponse)
    def admin_metrics_recent(
        _guard: None = Depends(_require_admin_key),
        limit: int = 200,
        service: str = "all",
        event_type: str | None = None,
    ) -> AdminEventsResponse:
        events = get_admin_metrics_store().get_recent_events(limit=limit, service=service, event_type=event_type)
        return AdminEventsResponse(events=events)

    @router.get("/admin/metrics/summary", response_model=AdminSummaryResponse)
    def admin_metrics_summary(
        _guard: None = Depends(_require_admin_key),
        minutes: int = 60,
        service: str = "all",
        event_type: str | None = None,
    ) -> AdminSummaryResponse:
        summary = get_admin_metrics_store().get_summary(
            time_range_minutes=minutes,
            service=service,
            event_type=event_type,
        )
        return AdminSummaryResponse(**summary)

    @router.get("/admin/metrics/events", response_model=AdminEventsResponse)
    def admin_metrics_events(
        _guard: None = Depends(_require_admin_key),
        limit: int = 200,
        service: str = "all",
        event_type: str | None = None,
    ) -> AdminEventsResponse:
        events = get_admin_metrics_store().get_recent_events(limit=limit, service=service, event_type=event_type)
        return AdminEventsResponse(events=events)

    @router.get("/admin/runtime/stt", response_model=RuntimeStateResponse)
    def admin_runtime_stt(_guard: None = Depends(_require_admin_key)) -> RuntimeStateResponse:
        return RuntimeStateResponse(service=get_stt_runtime_state())

    @router.get("/admin/runtime/parser", response_model=RuntimeStateResponse)
    def admin_runtime_parser(_guard: None = Depends(_require_admin_key)) -> RuntimeStateResponse:
        return RuntimeStateResponse(service=get_parser_runtime_state())

    @router.get("/admin/runtime/receipt", response_model=RuntimeStateResponse)
    def admin_runtime_receipt(_guard: None = Depends(_require_admin_key)) -> RuntimeStateResponse:
        return RuntimeStateResponse(service=get_receipt_runtime_state())

    @router.get("/admin/health/circuit")
    def admin_health_circuit(_guard: None = Depends(_require_admin_key)) -> dict:
        states = [
            get_stt_runtime_state(),
            get_parser_runtime_state(),
            get_receipt_runtime_state(),
            get_chat_runtime_state(),
        ]
        for state in states:
            state.pop("rate_window_size", None)
            state.pop("rate_limit", None)
        return {"services": states}

    @router.get("/admin/health/rate")
    def admin_health_rate(_guard: None = Depends(_require_admin_key)) -> dict:
        states = [
            get_stt_runtime_state(),
            get_parser_runtime_state(),
            get_receipt_runtime_state(),
            get_chat_runtime_state(),
        ]
        for state in states:
            state.pop("circuit_open", None)
            state.pop("circuit_open_until", None)
            state.pop("failures", None)
        return {"services": states}

    return router


def _to_transaction_response(transaction: Transaction) -> TransactionResponse:
    return TransactionResponse(
        amount=transaction.amount,
        currency=transaction.currency,
        item=transaction.item,
        merchant=transaction.merchant,
        category=transaction.category,
        transaction_type=transaction.transaction_type,
        date=transaction.date,
    )


def _to_receipt_response(receipt: ReceiptData) -> ReceiptResponse:
    return ReceiptResponse(
        merchant=receipt.merchant,
        total=receipt.total,
        currency=receipt.currency,
        date=receipt.issued_at,
        categoryName=receipt.category_name,
        item=receipt.item,
        needsReview=receipt.needs_review,
        totalConfidence=receipt.total_confidence,
    )


def _to_chat_history(items: list[ChatHistoryItem]) -> list[ChatMessage]:
    return [
        ChatMessage(role=item.role, content=item.content.strip(), created_at=item.created_at)
        for item in items
        if item.content.strip()
    ]


def _make_temp_path(filename: str | None, content_type: str | None) -> str:
    ext = _pick_ext(content_type, filename)
    temp_dir = tempfile.gettempdir()
    return os.path.join(temp_dir, f"upload_{uuid.uuid4()}{ext}")


def _pick_ext(content_type: str | None, filename: str | None) -> str:
    if content_type == "audio/ogg":
        return ".ogg"
    if content_type == "audio/webm":
        return ".webm"
    if content_type == "application/pdf":
        return ".pdf"
    if filename and "." in filename:
        return "." + filename.split(".")[-1].lower()
    return ".bin"


def _is_too_small_file(path: str) -> bool:
    try:
        return os.path.getsize(path) < 500
    except Exception:
        return True


def _cleanup_file(path: str) -> None:
    try:
        if os.path.exists(path):
            os.remove(path)
    except Exception:
        pass


async def _save_upload_limited(file: UploadFile, temp_path: str, max_bytes: int) -> int:
    total = 0
    with open(temp_path, "wb") as output:
        while True:
            chunk = await file.read(UPLOAD_CHUNK_BYTES)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError("FILE_TOO_LARGE")
            output.write(chunk)
    return total


def _validate_receipt_mime_or_raise(content_type: str | None, request_id: str) -> None:
    candidate = (content_type or "").strip().lower()
    if candidate not in RECEIPT_ALLOWED_MIME_TYPES:
        logger.error("[%s] ERROR: UNSUPPORTED_MIME", request_id)
        raise HTTPException(
            status_code=415,
            detail=_error_envelope(
                code="UNSUPPORTED_MIME",
                message="Unsupported file type.",
                request_id=request_id,
            ),
        )


def _request_id() -> str:
    return uuid.uuid4().hex


def _error_envelope(code: str, message: str, request_id: str | None) -> dict[str, dict[str, str]]:
    rid = request_id or _request_id()
    return {
        "error": {
            "code": code,
            "message": message,
            "request_id": rid,
        }
    }


def _service_error_to_http(error: Exception) -> tuple[int, str, str]:
    code = getattr(error, "code", None)
    if code:
        return _ERROR_MAP.get(str(code), _DEFAULT_ERROR)
    legacy_code = str(error).strip()
    if legacy_code in _ERROR_MAP:
        return _ERROR_MAP[legacy_code]
    return _DEFAULT_ERROR


def _log_http_error(request_id: str, error: HTTPException) -> None:
    detail = error.detail if isinstance(error.detail, dict) else {}
    error_payload = detail.get("error", {}) if isinstance(detail, dict) else {}
    code = error_payload.get("code", "HTTP_ERROR") if isinstance(error_payload, dict) else "HTTP_ERROR"
    logger.error("[%s] ERROR: %s", request_id, code)


def _require_admin_key(
    request: Request,
    x_admin_key: str | None = Header(default=None, alias="X-ADMIN-KEY"),
) -> None:
    request_id = _request_id()
    expected = os.getenv("ADMIN_API_KEY", "").strip()
    provided = (x_admin_key or "").strip()
    if not expected or provided != expected:
        raise HTTPException(
            status_code=401,
            detail=_error_envelope(
                code="UNAUTHORIZED",
                message="Invalid admin key.",
                request_id=request_id,
            ),
        )
