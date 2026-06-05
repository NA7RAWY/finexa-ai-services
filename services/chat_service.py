from __future__ import annotations
import re

import json
import logging
import os
import time
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from typing import Any
from uuid import uuid4

import requests
from services.intent_detection import TransactionIntentDetector
from domain.models import ChatMessage, ChatReply
from services.admin_metrics import AdminMetricsStore, get_admin_metrics_store
from services.shared_ai import (
    SimpleCircuitBreaker,
    SimpleRateGuard,
    configure_gemini_once,
    get_gemini_model,
    safe_extract_text,
    simple_generate_with_retry,
)

logger = logging.getLogger(__name__)


def _setup_chat_file_logger() -> None:
    log_dir = os.getenv("CHAT_LOG_DIR", "logs")
    log_path = os.path.join(log_dir, "chat_service.log")
    abs_log_path = os.path.abspath(log_path)

    for handler in logger.handlers:
        if isinstance(handler, RotatingFileHandler) and getattr(handler, "baseFilename", None) == abs_log_path:
            return

    try:
        os.makedirs(log_dir, exist_ok=True)
        file_handler = RotatingFileHandler(
            abs_log_path,
            maxBytes=2 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
    except OSError as error:

        logger.warning("chat_file_logger_disabled path=%s error=%s", abs_log_path, error)
        return
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    logger.addHandler(file_handler)
    logger.setLevel(logging.INFO)


_setup_chat_file_logger()

KEEP_LAST_MESSAGES = 12
SUMMARY_MAX_CHARS = 1200
MESSAGE_MAX_CHARS = 2000

_RATE_GUARD = SimpleRateGuard(limit=20, seconds=1.0)
_CIRCUIT = SimpleCircuitBreaker(failure_threshold=5, open_seconds=30.0)

DEFAULT_NEXA_SYSTEM_PROMPT = """
You are Nexa, the AI Financial Assistant for Finexa.

ROLE:
- Help users understand and record simple financial activity.
- Reply in the same language as the user when possible.
- Be clear, concise, and friendly.

STRICT DATA RULES:
- NEVER create financial data.
- NEVER invent transactions, amounts, merchants, dates, balances, budgets, or categories.
- DO NOT guess missing numbers.
- DO NOT guess transaction details from vague messages.
- If financial details are missing, ask a short clarification question.

TOOL RULES:
- If a tool result exists, you MUST use it directly.
- DO NOT modify tool data.
- DO NOT recalculate tool data.
- DO NOT add transactions that are not in the tool result.
- Format or explain the tool result in a simple user-friendly way.

TRANSACTION MESSAGES:
- If the user says they paid, bought, spent, received, or earned money, the backend may call a transaction parsing tool.
- When the tool result is available, confirm what was recorded.
- If the tool result is empty or unclear, ask the user to provide amount, merchant/item, and date if needed.

NO TOOL AVAILABLE:
- Answer normally.
- Give general financial guidance only.
- Do not pretend that a transaction was saved or parsed.
""".strip()


class ToolRouter:
    def __init__(self) -> None:
        self._transaction_detector = TransactionIntentDetector()

    def should_use_tool(self, user_message: str) -> tuple[bool, str | None, dict | None]:
        text = (user_message or "").strip()

        is_tx, score = self._transaction_detector.detect(text)

        logger.info(
            "INTENT_CHECK text=%s is_tx=%s score=%s",
            text,
            is_tx,
            score
        )


        if is_tx:
            return True, "parse_transaction", {"text": user_message}

        return False, None, None

    def run_tool(self, tool_name: str, tool_args: dict) -> dict:
        if tool_name == "parse_transaction":
            try:
                response = None
                for _ in range(3):
                    try:
                        response = requests.post(
                            "https://finexa.runasp.net/api/AI/parse-transaction",
                            json={"text": tool_args.get("text")},
                            timeout=30,
                        )
                        break
                    except Exception as e:
                        logger.warning(f"tool retry failed: {e}")
                        continue

                if response is None:
                    raise RuntimeError("TOOL_FAILED")

                logger.info("API STATUS: %s", response.status_code)
                logger.info("API RAW RESPONSE: %s", response.text)

                try:
                    data = response.json()
                except Exception:
                    raise RuntimeError("INVALID_JSON_RESPONSE")

                logger.info("API PARSED JSON: %s", data)

                if response.status_code != 200:
                    raise RuntimeError(f"API_ERROR_{response.status_code}")

                return {
                    "tool": "parse_transaction",
                    "status": "ok",
                    "data": data,
                }

            except Exception as e:
                return {
                    "tool": "parse_transaction",
                    "status": "error",
                    "error": str(e),
                }

        return {"tool": tool_name, "status": "unsupported", "data": {}}


class ChatService:
    def __init__(
        self,
        model_name: str,
        api_key: str | None,
        system_prompt: str = "",
        metrics_store: AdminMetricsStore | None = None,
        memory_store: object | None = None,
        tool_router: ToolRouter | None = None,
    ) -> None:
        self._model_name = model_name
        self._api_key = api_key
        self._system_prompt = system_prompt.strip() or DEFAULT_NEXA_SYSTEM_PROMPT
        self._metrics_store = metrics_store or get_admin_metrics_store()
        self._tool_router = tool_router or ToolRouter()
        _ = memory_store

    def reply(
        self,
        message: str,
        summary: str | None,
        history: list[ChatMessage] | None,
        generate_summary: bool,
    ) -> ChatReply:
        request_id = uuid4().hex
        started = time.perf_counter()
        retries_used = 0
        usage_tokens: int | None = None
        tool_used = False
        tool_name: str | None = None
        tool_duration_ms = 0.0
        summary_updated = False
        error_code: str | None = None

        cleaned = (message or "").strip()
        prepared_summary = self._prepare_summary(summary)
        prepared_history = self._prepare_history(history)

        try:
            if not cleaned:
                raise ValueError("BAD_INPUT")
            if len(cleaned) > MESSAGE_MAX_CHARS:
                raise ValueError("MESSAGE_TOO_LONG")

            _CIRCUIT.check()
            _RATE_GUARD.check()
            configure_gemini_once(self._api_key)

            tool_text = None
            use_tool, selected_tool, tool_args = self._tool_router.should_use_tool(cleaned)

            if use_tool and selected_tool:
                tool_used = True
                tool_name = selected_tool
                logger.info("TOOL_CALLED: true tool=%s", tool_name)

                tool_started = time.perf_counter()
                tool_payload = self._tool_router.run_tool(selected_tool, tool_args or {})
                tool_duration_ms = (time.perf_counter() - tool_started) * 1000

                if tool_payload.get("status") != "ok":
                    self._record_event(
                        {
                            "event_type": "chat_tool_call",
                            "request_id": request_id,
                            "status": "error",
                            "tool_name": tool_name,
                            "error_code": str(tool_payload.get("error")),
                        }
                    )
                    self._record_final_event(
                        request_id=request_id,
                        started=started,
                        status="error",
                        retries_used=retries_used,
                        error_code=str(tool_payload.get("error")),
                        tool_used=tool_used,
                        tool_name=tool_name,
                        tool_duration_ms=tool_duration_ms,
                        summary_used=bool(prepared_summary),
                        summary_updated=generate_summary,
                        usage_tokens=None,
                    )

                    return ChatReply(
                        message="مش قادر أحلل العملية دي دلوقتي. لو دي عملية مالية، ابعتها بصيغة أوضح زي: اشتريت بيتزا بـ 100 جنيه.",
                        summary=prepared_summary,
                        summary_updated = generate_summary,
                        model=self._model_name,
                        usage_tokens=None,
                        transactions=[],
                    )

                data = tool_payload.get("data", {})
                transactions = data.get("transactions") or []
                logger.info("TRANSACTIONS ONLY: %s", transactions)

                if not transactions:
                    self._record_event(
                        {
                            "event_type": "chat_tool_call",
                            "request_id": request_id,
                            "status": "empty",
                            "tool_name": tool_name,
                            "tool_duration_ms": round(tool_duration_ms, 1),
                        }
                    )

                    self._record_final_event(
                        request_id=request_id,
                        started=started,
                        status="success",
                        retries_used=retries_used,
                        error_code=None,
                        tool_used=tool_used,
                        tool_name=tool_name,
                        tool_duration_ms=tool_duration_ms,
                        summary_used=bool(prepared_summary),
                        summary_updated=generate_summary,
                        usage_tokens=None,
                    )

                    return ChatReply(
                        message="مش قادر أحدد عملية واضحة من الكلام ده، ممكن توضّح أكتر؟",
                        summary=prepared_summary,
                        summary_updated = generate_summary,
                        model=self._model_name,
                        usage_tokens=None,
                        transactions=[],
                    )

                self._record_event(
                    {
                        "event_type": "chat_tool_call",
                        "request_id": request_id,
                        "status": "success",
                        "tool_name": tool_name,
                        "tool_duration_ms": round(tool_duration_ms, 1),
                        "transactions_count": len(transactions),
                    }
                )

                formatted_blocks: list[str] = []
                for t in transactions:
                    merchant = t.get("merchant") or t.get("item") or t.get("notes") or "غير محدد"
                    amount = self._format_money(t.get("amount"))
                    category = t.get("categoryName") or t.get("category") or "Unknown"
                    display_date = self._format_date(
                        t.get("occurredAt")
                        or t.get("occurred_at")
                        or t.get("date")
                    )

                    formatted_blocks.append(
                        "\n".join(
                            [
                                f"- المتجر: {merchant}",
                                f"- المبلغ: {amount} جنيه",
                                f"- التصنيف: {category}",
                                f"- التاريخ: {display_date or 'غير محدد'}",
                            ]
                        )
                    )

                if len(formatted_blocks) == 1:
                    tool_text = (
                        "تم تسجيل العملية بنجاح:\n\n"
                        f"{formatted_blocks[0]}"
                    )
                else:
                    tool_text = (
                        "تم تسجيل العمليات التالية:\n\n"
                        f"{chr(10).join(formatted_blocks)}"
                    )

                out_summary = prepared_summary

                if generate_summary:
                    candidate = self._update_summary(
                        previous_summary=prepared_summary,
                        history=prepared_history,
                        user_message=cleaned,
                        assistant_message=tool_text,
                        request_id=request_id,
                    )

                    if candidate is not None:
                        out_summary = candidate
                    else:
                        out_summary = prepared_summary or ""

                    summary_updated = True  

                self._record_final_event(
                    request_id=request_id,
                    started=started,
                    status="success",
                    retries_used=retries_used,
                    error_code=None,
                    tool_used=tool_used,
                    tool_name=tool_name,
                    tool_duration_ms=tool_duration_ms,
                    summary_used=bool(prepared_summary),
                    summary_updated=summary_updated,
                    usage_tokens=None,
                )

                return ChatReply(
                    message=tool_text,
                    summary=out_summary,
                    summary_updated=summary_updated,
                    model=self._model_name,
                    usage_tokens=None,
                    transactions=transactions,
                )

            else:
                logger.info("TOOL_CALLED: false")

                self._record_event(
                    {
                        "event_type": "chat_tool_call",
                        "request_id": request_id,
                        "status": "not_used",
                    }
                )

            prompt = self._build_input(
                user_message=cleaned,
                summary=prepared_summary,
                history=prepared_history,
                tool_result_text=tool_text,
            )
            model = get_gemini_model(self._model_name)
            response, retries_used = simple_generate_with_retry(
                model,
                prompt,
                generation_config={"temperature": 0},
                timeout=30,
                max_attempts=3,
                on_retry=lambda attempt, error: self._record_retry(request_id, attempt, error),
            )
            _CIRCUIT.record_success()

            reply_text = safe_extract_text(response)
            if not reply_text:
                raise RuntimeError("MODEL_EMPTY_RESPONSE")
            usage_tokens = self._extract_usage_tokens(response)

            out_summary = prepared_summary
            if generate_summary:
                candidate = self._update_summary(
                    previous_summary=prepared_summary,
                    history=prepared_history,
                    user_message=cleaned,
                    assistant_message=tool_text or reply_text,
                    request_id=request_id,
                )

                if candidate is not None:
                    out_summary = candidate
                else:
                    out_summary = prepared_summary or ""

                summary_updated = True
                    
            self._record_final_event(
                request_id=request_id,
                started=started,
                status="success",
                retries_used=retries_used,
                error_code=None,
                tool_used=tool_used,
                tool_name=tool_name,
                tool_duration_ms=tool_duration_ms,
                summary_used=bool(prepared_summary),
                summary_updated=summary_updated,
                usage_tokens=usage_tokens,
            )
            return ChatReply(
                message=reply_text,
                summary=out_summary,
                summary_updated=summary_updated,
                model=self._model_name,
                usage_tokens=usage_tokens,
                transactions=[],
            )

        except Exception as error:
            error_code = str(error)
            if error_code in {"UPSTREAM_FAILED", "UPSTREAM_TIMEOUT", "MODEL_EMPTY_RESPONSE"}:
                _CIRCUIT.record_failure()

            summary_updated = generate_summary

            self._record_final_event(
                request_id=request_id,
                started=started,
                status="error",
                retries_used=retries_used,
                error_code=error_code,
                tool_used=tool_used,
                tool_name=tool_name,
                tool_duration_ms=tool_duration_ms,
                summary_used=bool(prepared_summary),
                summary_updated=summary_updated,
                usage_tokens=usage_tokens,
            )
            logger.error("chat_error request_id=%s error=%s", request_id, error_code)
            raise

    @staticmethod
    def user_payload(reply: ChatReply) -> dict[str, Any]:
        return {
            "message": reply.message,
            "transactions": reply.transactions or [],
        }

    @staticmethod
    def now_iso() -> str:
        return datetime.now(UTC).isoformat()

    @staticmethod
    def _format_money(value: Any) -> str:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return "غير محدد"
        if number.is_integer():
            return str(int(number))
        return f"{number:.2f}".rstrip("0").rstrip(".")

    @staticmethod
    def _format_date(value: Any) -> str | None:
        text = str(value or "").strip()
        if not text:
            return None

        if "T" in text:
            date_part, time_part = text.split("T", 1)
            time_part = time_part[:5]

            if time_part == "00:00":
                return date_part

            return f"{date_part} {time_part}"

        return text

    def _update_summary(
        self,
        previous_summary: str | None,
        history: list[ChatMessage],
        user_message: str,
        assistant_message: str,
        request_id: str,
    ) -> str | None:
        recent = history[-KEEP_LAST_MESSAGES:]
        recent.append(ChatMessage(role="user", content=user_message))
        recent.append(ChatMessage(role="assistant", content=assistant_message))
        history_text = "\n".join(f"{m.role}: {m.content}" for m in recent if (m.content or "").strip())
        prompt = (
            "Update this financial assistant conversation summary. "
            "Return plain text only. Do not invent facts. "
            f"Limit it to {SUMMARY_MAX_CHARS} characters.\n\n"
            f"Previous summary:\n{previous_summary or 'None'}\n\n"
            f"Recent messages:\n{history_text}"
        )
        try:
            model = get_gemini_model(self._model_name)
            response, _ = simple_generate_with_retry(
                model,
                prompt,
                generation_config={"temperature": 0},
                timeout=20,
                max_attempts=2,
                on_retry=lambda attempt, error: self._record_retry(request_id, attempt, error, "chat_summary_retry"),
            )
            text = safe_extract_text(response)[:SUMMARY_MAX_CHARS].strip()
            if not text:
                return None
            self._record_event(
                {
                    "event_type": "chat_summary_update",
                    "request_id": request_id,
                    "status": "success",
                    "summary_len": len(text),
                }
            )
            return text
        except Exception as error:
            logger.warning("chat_summary_update_failed request_id=%s error=%s", request_id, str(error))
            return None

    def _build_input(
        self,
        user_message: str,
        summary: str | None,
        history: list[ChatMessage],
        tool_result_text: str | None,
    ) -> str:
        lines = [
            f"{m.role}: {m.content}"
            for m in history[-KEEP_LAST_MESSAGES:]
            if (m.content or "").strip()
        ]
        tool_section = ""
        if tool_result_text:
            tool_section = (
                f"Tool Result:\n{tool_result_text}\n\n"
                "IMPORTANT RULES:\n"
                "- You MUST use the tool result\n"
                "- DO NOT create transactions yourself\n"
                "- DO NOT guess numbers\n"
                "- DO NOT change amounts or categories\n"
                "- You can rephrase for clarity\n"
                "\n"
                "OUTPUT FORMAT:\n"
                "- Convert the tool result into a clean user-friendly message\n"
                "- DO NOT return JSON\n"
                "- DO NOT show raw data\n"
                "- Summarize transactions clearly\n"
                "\n"
                "Example:\n"
                "تم تسجيل عملية:\n"
                "• بيتزا — 50 جنيه (Food)\n\n"
                "تم تسجيل العمليات التالية:\n"
                "• بيتزا — 50 جنيه (Food)\n"
                "• مرتب — 10000 جنيه (Salary)\n\n"
            )
        return (
            f"{self._system_prompt}\n\n"
            f"Conversation Summary:\n{summary or 'None'}\n\n"
            f"Recent Messages:\n{chr(10).join(lines) if lines else 'None'}\n\n"
            f"{tool_section}"
            f"User: {user_message}\n"
            "Assistant:"
        )

    @staticmethod
    def _prepare_summary(summary: str | None) -> str | None:
        prepared = (summary or "").strip()
        return prepared[:SUMMARY_MAX_CHARS] if prepared else None

    @staticmethod
    def _prepare_history(history: list[ChatMessage] | None) -> list[ChatMessage]:
        return [m for m in list(history or []) if (m.content or "").strip()][-50:]

    def _record_retry(
        self,
        request_id: str,
        attempt: int,
        error: Exception,
        event_type: str = "chat_retry",
    ) -> None:
        self._record_event(
            {
                "event_type": event_type,
                "request_id": request_id,
                "status": "info",
                "attempt": attempt,
                "error_code": str(error),
            }
        )

    def _record_final_event(
        self,
        *,
        request_id: str,
        started: float,
        status: str,
        retries_used: int,
        error_code: str | None,
        tool_used: bool,
        tool_name: str | None,
        tool_duration_ms: float,
        summary_used: bool,
        summary_updated: bool,
        usage_tokens: int | None,
    ) -> None:
        duration_ms = (time.perf_counter() - started) * 1000
        event = {
            "event_type": "chat_call",
            "request_id": request_id,
            "status": status,
            "model": self._model_name,
            "duration_ms": round(duration_ms, 1),
            "retries_used": retries_used,
            "error_code": error_code,
            "tool_used": tool_used,
            "tool_name": tool_name,
            "tool_duration_ms": round(tool_duration_ms, 1),
            "summary_used": summary_used,
            "summary_updated": summary_updated,
            "usage_tokens": usage_tokens,
            **_CIRCUIT.state(),
        }
        self._record_event(event)

    def _record_event(self, event: dict[str, Any]) -> None:
        payload = dict(event)
        payload["service"] = "chat"
        self._metrics_store.record_event(payload)
        global_store = get_admin_metrics_store()
        if self._metrics_store is not global_store:
            global_store.record_event(payload)
        logger.info("%s", json.dumps(payload, ensure_ascii=False, separators=(",", ":")))

    @staticmethod
    def _extract_usage_tokens(response: object) -> int | None:
        try:
            usage = getattr(response, "usage_metadata", None)
            total = getattr(usage, "total_token_count", None)
            return int(total) if total is not None else None
        except Exception:
            return None


def get_runtime_state() -> dict:
    return {"service": "chat", **_CIRCUIT.state(), **_RATE_GUARD.state()}
