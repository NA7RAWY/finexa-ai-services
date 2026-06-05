from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime, timedelta
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

from domain.models import Transaction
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

_RATE_GUARD = SimpleRateGuard(limit=10, seconds=1.0)
_CIRCUIT = SimpleCircuitBreaker(failure_threshold=5, open_seconds=30.0)

BRAND_MAP: dict[str, str] = {
    "بيتزا هت": "Pizza Hut",
    "دومينوز": "Domino's",
    "بابا جونز": "Papa John's",
    "ماكدونالدز": "McDonald's",
    "ماك": "McDonald's",
    "كنتاكي": "KFC",
    "كفسي": "KFC",
    "برجر كنج": "Burger King",
    "هارديز": "Hardee's",
    "كارفور": "Carrefour",
    "هايبر وان": "Hyper One",
    "سبينيس": "Spinneys",
    "مترو": "Metro Market",
    "فتح الله": "Fathalla Market",
    "طلبات": "Talabat",
    "ستاربكس": "Starbucks",
    "دانكن": "Dunkin'",
}

ARABIC_MONTHS = {
    "يناير": 1,
    "فبراير": 2,
    "مارس": 3,
    "ابريل": 4,
    "أبريل": 4,
    "مايو": 5,
    "يونيو": 6,
    "يوليو": 7,
    "اغسطس": 8,
    "أغسطس": 8,
    "سبتمبر": 9,
    "اكتوبر": 10,
    "أكتوبر": 10,
    "نوفمبر": 11,
    "ديسمبر": 12,
}

INCOME_KEYWORDS = (
    "قبضت",
    "دخل",
    "استلمت",
    "كسبت",
    "راتب",
    "مرتب",
    "حولولي",
    "جالي",
    "وصلني",
    "bonus",
    "refund",
    "cashback",
    "salary",
    "income",
    "received",
)

EXPENSE_KEYWORDS = (
    "دفعت",
    "صرفت",
    "اشتريت",
    "اتكلفت",
    "سحبت",
    "فاتورة",
    "قسط",
    "ايجار",
    "إيجار",
    "مصاريف",
    "مصروف",
    "حولت",
    "ارسلت",
    "أرسلت",
    "paid",
    "spent",
    "bought",
    "purchase",
    "bill",
    "rent",
    "sent",
)

CURRENCY_ALIASES = {
    "جنيه": "EGP",
    "ج.م": "EGP",
    "egp": "EGP",
    "le": "EGP",
    "دولار": "USD",
    "usd": "USD",
    "$": "USD",
    "يورو": "EUR",
    "eur": "EUR",
    "ريال": "SAR",
    "sar": "SAR",
}

BASE_CATEGORIES = {
    "income": ["Salary", "Freelance", "Business", "Investments", "Bonus", "Gift", "Other Income"],
    "expense": [
        "Food",
        "Drinks",
        "Groceries",
        "Transport",
        "Shopping",
        "Bills",
        "Rent",
        "Entertainment",
        "Electronics",
        "Health",
        "Education",
        "Travel",
        "Subscriptions",
        "Gym",
        "Other Expense",
    ],
}


class ParserService:
    def __init__(self, model_name: str, app_tz: str, api_key: str | None) -> None:
        self._model_name = model_name
        self._app_tz = app_tz
        self._api_key = api_key

    def parse_transaction(
        self,
        user_text: str,
        available_categories: list[str] | None = None,
    ) -> dict[str, list[Transaction]]:
        request_id = uuid4().hex
        started = time.perf_counter()
        retries_used = 0
        json_repair_used = False
        fallback_used = False
        currency_overridden = False
        currency_detected: str | None = None
        cleaned_text = (user_text or "").strip()
        input_len = len(cleaned_text)
        all_categories = self._build_allowed_categories(available_categories)

        try:
            if len(cleaned_text) < 4 or len(cleaned_text) > 1000:
                raise ValueError("BAD_INPUT")

            _CIRCUIT.check()
            _RATE_GUARD.check()
            configure_gemini_once(self._api_key)

            model = get_gemini_model(self._model_name)
            response, retries_used = simple_generate_with_retry(
                model,
                self._build_prompt(cleaned_text, self._today_iso(), all_categories),
                generation_config={
                    "temperature": 0,
                    "response_mime_type": "application/json",
                },
                timeout=15,
                max_attempts=2,
                on_retry=lambda attempt, error: self._record_retry(request_id, attempt, error),
            )
            _CIRCUIT.record_success()

            text_out = safe_extract_text(response)
            if not text_out:
                raise RuntimeError("MODEL_EMPTY_RESPONSE")

            parsed_json, json_repair_used = self._extract_json_with_repair(
                text_out=text_out,
                request_id=request_id,
                model=model,
            )
            transactions_raw = self._extract_transactions_list(parsed_json)
            if not transactions_raw:
                transactions_raw = self.fallback_parse(cleaned_text).get("transactions", [])
                fallback_used = bool(transactions_raw)

            currency_detected = self._detect_currency_from_text(cleaned_text)
            forced_date = self.infer_date_from_text(cleaned_text)
            forced_time = self.infer_time_from_text(cleaned_text)
            transactions = self._build_transactions(
                transactions_raw,
                cleaned_text=cleaned_text,
                forced_date=forced_date,
                forced_time=forced_time,
                currency_detected=currency_detected,
                all_categories=all_categories,
            )
            currency_overridden = bool(currency_detected)
            if not transactions:
                fallback_raw = self.fallback_parse(cleaned_text).get("transactions", [])
                fallback_used = bool(fallback_raw)
                transactions = self._build_transactions(
                    fallback_raw,
                    cleaned_text=cleaned_text,
                    forced_date=forced_date,
                    forced_time=forced_time,
                    currency_detected=currency_detected,
                    all_categories=all_categories,
                )

            if not transactions:
                raise ValueError("BAD_INPUT")

            self._record_final(
                request_id=request_id,
                started=started,
                status="success",
                retries_used=retries_used,
                error_code=None,
                input_len=input_len,
                json_repair_used=json_repair_used,
                fallback_used=fallback_used,
                transactions_count=len(transactions),
                currency_detected=currency_detected,
                currency_overridden=currency_overridden,
            )
            return {"transactions": transactions}

        except Exception as error:
            error_code = str(error)
            if error_code in {"UPSTREAM_FAILED", "UPSTREAM_TIMEOUT", "MODEL_EMPTY_RESPONSE", "MODEL_INVALID_JSON"}:
                _CIRCUIT.record_failure()
            self._record_final(
                request_id=request_id,
                started=started,
                status="error",
                retries_used=retries_used,
                error_code=error_code,
                input_len=input_len,
                json_repair_used=json_repair_used,
                fallback_used=fallback_used,
                transactions_count=0,
                currency_detected=currency_detected,
                currency_overridden=currency_overridden,
            )
            logger.error("parser_error request_id=%s error=%s", request_id, error_code)
            raise

    def infer_transaction_type_from_text(self, text: str) -> str | None:
        lowered = (text or "").lower()
        has_income = any(keyword in lowered for keyword in INCOME_KEYWORDS)
        has_expense = any(keyword in lowered for keyword in EXPENSE_KEYWORDS)
        if has_income and not has_expense:
            return "income"
        if has_expense and not has_income:
            return "expense"
        return None

    def infer_date_from_text(self, user_text: str) -> str | None:
        lowered = self._normalize_digits(user_text or "").strip().lower()
        today = datetime.now(ZoneInfo(self._app_tz)).date()
        if "النهاردة" in lowered or "اليوم" in lowered or "today" in lowered:
            return today.isoformat()
        if "امبارح" in lowered or "أمس" in lowered or "امس" in lowered or "yesterday" in lowered:
            return (today - timedelta(days=1)).isoformat()
        if "بكره" in lowered or "بكرا" in lowered or "غدا" in lowered or "tomorrow" in lowered:
            return (today + timedelta(days=1)).isoformat()

        full = re.search(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b", lowered)
        if full:
            year, month, day = map(int, full.groups())
            if self._valid_date_parts(year, month, day):
                return f"{year:04d}-{month:02d}-{day:02d}"

        short = re.search(r"\b(\d{1,2})[-/](\d{1,2})(?:[-/](\d{2,4}))?\b", lowered)
        if short:
            day = int(short.group(1))
            month = int(short.group(2))
            raw_year = short.group(3)
            year = int(raw_year) if raw_year else today.year
            if year < 100:
                year += 2000
            if self._valid_date_parts(year, month, day):
                return f"{year:04d}-{month:02d}-{day:02d}"

        month_match = re.search(
            r"\b(\d{1,2})\s+(يناير|فبراير|مارس|ابريل|أبريل|مايو|يونيو|يوليو|اغسطس|أغسطس|سبتمبر|اكتوبر|أكتوبر|نوفمبر|ديسمبر)\s*(\d{4})?\b",
            lowered,
        )
        if month_match:
            day = int(month_match.group(1))
            month = ARABIC_MONTHS[month_match.group(2)]
            year = int(month_match.group(3)) if month_match.group(3) else today.year
            if self._valid_date_parts(year, month, day):
                return f"{year:04d}-{month:02d}-{day:02d}"
        return None

    def infer_time_from_text(self, user_text: str) -> str | None:
        normalized = self._normalize_digits(user_text or "")
        lowered = normalized.lower()

        marker_pattern = (
            r"الصبح|صباحا|صباحًا|صباح|الفجر|فجرا|فجرًا|فجر|"
            r"مساء|مساءً|بليل|بالليل|ليلا|ليلًا|ليل|العصر|عصر|الظهر|ظهر|"
            r"am|pm|a\.m\.|p\.m\."
        )
        hour_pattern = r"(2[0-3]|1[0-2]|0?[1-9])"
        minute_pattern = r"(?::([0-5]\d))?"

        labeled = re.search(
            rf"(?:ال)?ساع[هة]\s+{hour_pattern}(?!\d){minute_pattern}\s*({marker_pattern})?",
            lowered,
        )
        if labeled:
            hour = int(labeled.group(1))
            minute = int(labeled.group(2) or 0)
            marker = labeled.group(3)
            context = lowered[max(0, labeled.start() - 24) : labeled.end() + 24]
            return self._format_inferred_time(hour, minute, marker, context, "")

        labeled_fraction = re.search(
            rf"(?:ال)?ساع[هة]\s+(1[0-2]|0?[1-9])(?!\d)\s*"
            rf"(ونص|و نص|و نصف|وربع|و ربع|الا ربع|إلا ربع)\s*({marker_pattern})?",
            lowered,
        )
        if labeled_fraction:
            hour = int(labeled_fraction.group(1))
            phrase = labeled_fraction.group(2)
            marker = labeled_fraction.group(3)
            hour, minute = self._apply_fraction_phrase(hour, phrase)
            context = lowered[max(0, labeled_fraction.start() - 24) : labeled_fraction.end() + 24]
            return self._format_inferred_time(hour, minute, marker, context, phrase)

        english = re.search(rf"\b(1[0-2]|0?[1-9])(?!\d){minute_pattern}\s*(am|pm|a\.m\.|p\.m\.)\b", lowered)
        if english and not self._time_match_near_currency(lowered, english.start(), english.end()):
            hour = int(english.group(1))
            minute = int(english.group(2) or 0)
            marker = english.group(3)
            context = lowered[max(0, english.start() - 24) : english.end() + 24]
            return self._format_inferred_time(hour, minute, marker, context, "")

        marked = re.search(rf"\b(1[0-2]|0?[1-9])(?!\d){minute_pattern}\s*({marker_pattern})\b", lowered)
        if marked and not self._time_match_near_currency(lowered, marked.start(), marked.end()):
            hour = int(marked.group(1))
            minute = int(marked.group(2) or 0)
            marker = marked.group(3)
            context = lowered[max(0, marked.start() - 24) : marked.end() + 24]
            return self._format_inferred_time(hour, minute, marker, context, "")

        fraction = re.search(
            rf"\b(1[0-2]|0?[1-9])(?!\d)\s*"
            rf"(ونص|و نص|و نصف|وربع|و ربع|الا ربع|إلا ربع)\s*({marker_pattern})?\b",
            lowered,
        )
        if fraction and not self._time_match_near_currency(lowered, fraction.start(), fraction.end()):
            hour = int(fraction.group(1))
            phrase = fraction.group(2)
            marker = fraction.group(3)
            hour, minute = self._apply_fraction_phrase(hour, phrase)
            context = lowered[max(0, fraction.start() - 24) : fraction.end() + 24]
            return self._format_inferred_time(hour, minute, marker, context, phrase)

        plain_24h = re.search(r"(?<![\d:/-])([01]?\d|2[0-3]):([0-5]\d)(?![:\d/-])", lowered)
        if plain_24h and not self._time_match_near_currency(lowered, plain_24h.start(), plain_24h.end()):
            hour = int(plain_24h.group(1))
            minute = int(plain_24h.group(2))
            return f"{hour:02d}:{minute:02d}"

        return None

    @staticmethod
    def _apply_fraction_phrase(hour: int, phrase: str) -> tuple[int, int]:
        if phrase in {"ونص", "و نص", "و نصف"}:
            return hour, 30
        if phrase in {"وربع", "و ربع"}:
            return hour, 15
        if phrase in {"الا ربع", "إلا ربع"}:
            return hour - 1, 45
        return hour, 0

    @classmethod
    def _format_inferred_time(
        cls,
        hour: int,
        minute: int,
        meridiem: str | None,
        context: str,
        phrase: str,
    ) -> str | None:
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            return None

        marker = (meridiem or "").lower()
        if marker in {"بليل", "بالليل", "ليلا", "ليلًا", "ليل"} and hour == 12:
            hour = 0
        elif marker in {"الظهر", "ظهر"} and hour == 12:
            hour = 12
        elif cls._is_pm_marker(marker) and 1 <= hour <= 11:
            hour += 12
        elif cls._is_am_marker(marker) and hour == 12:
            hour = 0
        elif not marker:
            if phrase and cls._has_evening_context(context) and 1 <= hour <= 11:
                hour += 12
            elif not phrase and cls._has_evening_context(context) and 1 <= hour <= 11:
                hour += 12
            elif not phrase and cls._has_implicit_evening_context(context) and 1 <= hour <= 11:
                hour += 12

        return f"{hour:02d}:{minute:02d}"

    @staticmethod
    def _has_evening_context(text: str) -> bool:
        return any(
            token in text
            for token in ("مساء", "بليل", "بالليل", "ليلا", "ليلًا", "ليل", "العصر", "عصر", "night", "evening")
        )

    @staticmethod
    def _has_morning_context(text: str) -> bool:
        return any(token in text for token in ("الصبح", "صباح", "الفجر", "فجر", "morning"))

    @staticmethod
    def _is_am_marker(marker: str) -> bool:
        return marker in {"am", "a.m.", "الصبح", "صباح", "صباحا", "صباحًا", "الفجر", "فجرا", "فجرًا", "فجر"}

    @staticmethod
    def _is_pm_marker(marker: str) -> bool:
        return marker in {"pm", "p.m.", "مساء", "مساءً", "بليل", "بالليل", "ليلا", "ليلًا", "ليل", "العصر", "عصر"}

    @staticmethod
    def _has_implicit_evening_context(text: str) -> bool:
        return any(
            token in text
            for token in (
                "اكل",
                "أكل",
                "أكلت",
                "اتعش",
                "عشا",
                "عشاء",
                "dinner",
                "eat",
                "food",
            )
        )

    @staticmethod
    def _time_match_near_currency(text: str, start: int, end: int) -> bool:
        after = text[end : end + 14].lower()
        before = text[max(0, start - 14) : start].lower()
        currency_tokens = ("جنيه", "ج.م", "egp", "دولار", "usd", "ريال", "sar", "$", "يورو", "eur")
        return any(token in after or token in before for token in currency_tokens)

    @staticmethod
    def _merge_date_and_time(date_value: str | None, time_value: str | None) -> str | None:
        if not date_value:
            return None

        date_text = str(date_value).strip()
        datetime_match = re.fullmatch(r"(\d{4}-\d{2}-\d{2})[T\s](\d{2}):(\d{2})(?::\d{2})?", date_text)
        if datetime_match:
            date_part = datetime_match.group(1)
            if time_value:
                return f"{date_part}T{time_value}:00"
            return f"{date_part}T{datetime_match.group(2)}:{datetime_match.group(3)}:00"

        date_match = re.fullmatch(r"(\d{4}-\d{2}-\d{2})", date_text)
        if not date_match:
            return None
        final_time = time_value or "00:00"
        if not re.fullmatch(r"\d{2}:\d{2}", final_time):
            return None
        return f"{date_match.group(1)}T{final_time}:00"

    @staticmethod
    def build_datetime(date: str | None, time_value: str | None) -> str | None:
        return ParserService._merge_date_and_time(date, time_value)

    def normalize_merchant(self, name: str | None) -> str | None:
        if not name:
            return None
        compact = re.sub(r"\s+", " ", name).strip()
        if re.search(r"[A-Za-z]", compact):
            return compact
        no_al_prefix = re.sub(r"^ال", "", compact)
        return BRAND_MAP.get(compact) or BRAND_MAP.get(no_al_prefix) or compact

    def fallback_parse(self, text: str) -> dict[str, list[dict[str, Any]]]:
        normalized = self._normalize_digits(text or "")
        lowered = normalized.lower()
        has_financial_signal = (
            any(keyword in lowered for keyword in INCOME_KEYWORDS)
            or any(keyword in lowered for keyword in EXPENSE_KEYWORDS)
            or self._detect_currency_from_text(lowered) is not None
        )
        if not has_financial_signal:
            return {"transactions": []}

        date = self.infer_date_from_text(normalized)
        time_value = self.infer_time_from_text(normalized)
        final_date = self._merge_date_and_time(date, time_value)
        transactions: list[dict[str, Any]] = []
        for match in re.finditer(r"(?<![\d:/-])\d+(?:[.,]\d{1,2})?(?![\d:/-])", normalized):
            raw = match.group(0)
            if self._looks_like_noise_number(raw, normalized, match.start(), match.end()):
                continue
            amount = self._as_float(raw)
            if amount is None or amount < 1:
                continue
            transactions.append(
                {
                    "item": None,
                    "amount": amount,
                    "currency": self._detect_currency_from_text(lowered) or "EGP",
                    "merchant": self._guess_merchant_from_text(normalized),
                    "category": None,
                    "transaction_type": self.infer_transaction_type_from_text(lowered) or "expense",
                    "date": final_date,
                }
            )
        return {"transactions": transactions[:5]}

    def _build_transactions(
        self,
        raw_transactions: list[dict[str, Any]],
        *,
        cleaned_text: str,
        forced_date: str | None,
        forced_time: str | None,
        currency_detected: str | None,
        all_categories: list[str],
    ) -> list[Transaction]:
        results: list[Transaction] = []
        for raw in raw_transactions:
            tx = dict(raw)
            amount = self._as_float(tx.get("amount"))
            if amount is None:
                # Final API transactions need a number. Draft/incomplete transactions are intentionally not returned.
                continue
            currency = self._normalize_currency(tx.get("currency")) or "EGP"
            if currency_detected:
                currency = currency_detected
            tx_type = self._as_optional_str(tx.get("transaction_type"))
            if tx_type not in {"expense", "income"}:
                tx_type = self._infer_transaction_type_local(cleaned_text, tx) or "expense"
            category = self._as_optional_str(tx.get("category"))
            if category not in all_categories:
                if tx_type == "income":
                    category = "Other Income"
                else:
                    category = "Other Expense"
            raw_date = self._as_optional_str(tx.get("date")) or forced_date
            datetime_value = self._merge_date_and_time(raw_date, forced_time)
            results.append(
                Transaction(
                    amount=amount,
                    currency=currency,
                    item=self._as_optional_str(tx.get("item")),
                    merchant=self.normalize_merchant(self._as_optional_str(tx.get("merchant"))),
                    category=category,
                    transaction_type=tx_type,
                    date=datetime_value,
                )
            )
        return results

    @staticmethod
    def _build_allowed_categories(available_categories: list[str] | None = None) -> list[str]:
        extra = available_categories or []
        return list(dict.fromkeys(BASE_CATEGORIES["income"] + BASE_CATEGORIES["expense"] + extra))

    def _infer_transaction_type_local(self, full_text: str, tx: dict[str, Any]) -> str | None:
        amount = self._as_float(tx.get("amount"))
        if amount is None:
            return self.infer_transaction_type_from_text(full_text)
        lowered = (full_text or "").lower()
        anchor = lowered.find(str(int(amount)) if amount.is_integer() else str(amount))
        if anchor < 0:
            return self.infer_transaction_type_from_text(full_text)
        window = lowered[max(0, anchor - 40) : anchor + 40]
        return self.infer_transaction_type_from_text(window) or self.infer_transaction_type_from_text(full_text)

    def _extract_json_with_repair(
        self,
        *,
        text_out: str,
        request_id: str,
        model: Any,
    ) -> tuple[dict[str, Any], bool]:
        parsed = self._extract_json_object(text_out)
        if parsed is not None:
            return parsed, False

        repair_prompt = (
            "Fix this into valid JSON only. No markdown. No explanation. "
            "Keep the same data and schema.\n\n"
            f"{text_out}"
        )
        response, _ = simple_generate_with_retry(
            model,
            repair_prompt,
            generation_config={"temperature": 0},
            timeout=20,
            max_attempts=1,
            on_retry=lambda attempt, error: self._record_retry(request_id, attempt, error, "parser_json_repair_retry"),
        )
        repair_text = safe_extract_text(response)
        if not repair_text:
            raise RuntimeError("MODEL_EMPTY_RESPONSE")
        parsed = self._extract_json_object(repair_text)
        if parsed is None:
            raise RuntimeError("MODEL_INVALID_JSON")
        return parsed, True

    @staticmethod
    def _extract_json_object(text: str) -> dict[str, Any] | None:
        cleaned = re.sub(r"```json|```", "", text or "").strip()
        decoder = json.JSONDecoder()
        for match in re.finditer(r"\{", cleaned):
            try:
                obj, _ = decoder.raw_decode(cleaned[match.start() :])
            except Exception:
                continue
            if isinstance(obj, dict):
                return obj
        return None

    @staticmethod
    def _extract_transactions_list(parsed_json: dict[str, Any]) -> list[dict[str, Any]]:
        raw = parsed_json.get("transactions") if isinstance(parsed_json, dict) else None
        if isinstance(raw, list):
            return [item for item in raw if isinstance(item, dict)]
        keys = {"amount", "currency", "merchant", "category", "transaction_type", "date", "time", "item"}
        if isinstance(parsed_json, dict) and any(key in parsed_json for key in keys):
            return [parsed_json]
        return []

    def _build_prompt(self, user_text: str, today_iso: str, all_categories: list[str]) -> str:
        categories_str = ", ".join(sorted(all_categories))

        return f"""
    You are a strict financial transaction extractor.

    Return VALID JSON only. No markdown. No explanation.

    Allowed categories:
    {categories_str}

    Return exactly this schema:
    {{
    "transactions": [
        {{
        "item": null,
        "amount": null,
        "currency": "EGP",
        "merchant": null,
        "category": null,
        "transaction_type": null,
        "date": null
        }}
    ]
    }}

    Rules:
    - Extract only financial transactions explicitly mentioned in the text.
    - If no transaction exists, return {{"transactions":[]}}.
    - Do not invent missing data.
    - amount must be a number, not text.
    - currency defaults to "EGP" unless another currency is clearly mentioned.
    - transaction_type must be "expense" when the user paid/spent/bought.
    - transaction_type must be "income" when the user received/earned money.
    - category must be exactly one of Allowed categories. If unclear, use null.
    - merchant is the store/person/place only if clearly mentioned.
    - item is a short description of what was bought or received.
    - date must be null unless the text clearly mentions a date.
    - If date is mentioned, return it as: YYYY-MM-DDTHH:mm:00.
    - If date is mentioned but time is not mentioned, use: YYYY-MM-DDT00:00:00.
    - Use this date as today: {today_iso}.
    - Do not return a separate time field.

    Text:
    {user_text}
    """.strip()

    def _today_iso(self) -> str:
        return datetime.now(ZoneInfo(self._app_tz)).date().isoformat()

    def _record_retry(
        self,
        request_id: str,
        attempt: int,
        error: Exception,
        event_type: str = "parser_retry",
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

    def _record_final(
        self,
        *,
        request_id: str,
        started: float,
        status: str,
        retries_used: int,
        error_code: str | None,
        input_len: int,
        json_repair_used: bool,
        fallback_used: bool,
        transactions_count: int,
        currency_detected: str | None,
        currency_overridden: bool,
    ) -> None:
        self._record_event(
            {
                "event_type": "parser_call",
                "request_id": request_id,
                "status": status,
                "model": self._model_name,
                "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                "retries_used": retries_used,
                "error_code": error_code,
                "input_len": input_len,
                "json_repair_used": json_repair_used,
                "fallback_used": fallback_used,
                "transactions_count": transactions_count,
                "currency_detected": currency_detected,
                "currency_overridden": currency_overridden,
                **_CIRCUIT.state(),
            }
        )

    @staticmethod
    def _record_event(event: dict[str, Any]) -> None:
        payload = dict(event)
        payload["service"] = "parser"
        logger.info("%s", json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
        get_admin_metrics_store().record_event(payload)

    @staticmethod
    def _normalize_digits(text: str) -> str:
        return text.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")).replace("٫", ".")

    @staticmethod
    def _as_optional_str(value: Any) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    @staticmethod
    def _as_float(value: Any) -> float | None:
        if value is None:
            return None
        try:
            return float(str(value).replace(",", "").strip())
        except Exception:
            return None

    @staticmethod
    def _normalize_currency(value: Any) -> str | None:
        text = str(value or "").strip().lower()
        if not text:
            return None
        return CURRENCY_ALIASES.get(text, text.upper())

    @staticmethod
    def _normalize_time(value: Any) -> str | None:
        text = ParserService._as_optional_str(value)
        if not text:
            return None
        text = ParserService._normalize_digits(text).lower()
        match = re.fullmatch(r"([01]?\d|2[0-3]):([0-5]\d)(?::[0-5]\d)?", text)
        if match:
            return f"{int(match.group(1)):02d}:{int(match.group(2)):02d}"
        match = re.fullmatch(r"(0?[1-9]|1[0-2])(?::([0-5]\d))?\s*(am|pm|a\.m\.|p\.m\.)", text)
        if match:
            hour = int(match.group(1))
            minute = int(match.group(2) or 0)
            marker = match.group(3)
            if marker in {"pm", "p.m."} and hour != 12:
                hour += 12
            elif marker in {"am", "a.m."} and hour == 12:
                hour = 0
            return f"{hour:02d}:{minute:02d}"
        return None

    @staticmethod
    def _detect_currency_from_text(text: str) -> str | None:
        lowered = (text or "").lower()
        for token, currency in CURRENCY_ALIASES.items():
            if token in lowered:
                return currency
        return None

    @staticmethod
    def _valid_date_parts(year: int, month: int, day: int) -> bool:
        return 2010 <= year <= 2100 and 1 <= month <= 12 and 1 <= day <= 31

    @staticmethod
    def _looks_like_noise_number(raw: str, text: str, start: int, end: int) -> bool:
        amount = ParserService._as_float(raw)
        if amount is None:
            return True
        if 1900 <= amount <= 2100 and float(amount).is_integer():
            return True
        before = text[max(0, start - 2) : start]
        after = text[end : end + 2]
        if "/" in before + after or ":" in before + after or "-" in before + after:
            return True
        nearby = text[max(0, start - 15) : end + 15].lower()
        if amount <= 24 and any(token in nearby for token in ("الساعة", "الساعه", "am", "pm", "صباح", "مساء", "بليل", "بالليل")):
            return True
        if any(unit in nearby for unit in ("kg", "كيلو", "qty", "quantity", "عدد")) and amount <= 20:
            return True
        return False

    @staticmethod
    def _guess_merchant_from_text(text: str) -> str | None:
        lowered = text.lower()
        for raw, normalized in BRAND_MAP.items():
            if raw.lower() in lowered or normalized.lower() in lowered:
                return normalized
        return None


def get_runtime_state() -> dict:
    return {"service": "parser", **_CIRCUIT.state(), **_RATE_GUARD.state()}
