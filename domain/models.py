from dataclasses import dataclass
from typing import Any, Literal


TransactionType = Literal["expense", "income"]


@dataclass(slots=True)
class Transaction:
    amount: float | None = None
    currency: str = "EGP"
    item: str | None = None
    merchant: str | None = None
    category: str | None = None
    transaction_type: TransactionType | None = None
    date: str | None = None


@dataclass(slots=True)
class ReceiptData:
    merchant: str | None = None
    total: float | None = None
    currency: str = "EGP"
    issued_at: str | None = None
    category_name: str = "Receipt"
    item: str = "Receipt Scan"
    needs_review: bool = True
    total_confidence: float = 0.0


@dataclass(slots=True)
class ChatMessage:
    role: Literal["user", "assistant", "system"]
    content: str
    created_at: str | None = None


@dataclass(slots=True)
class ChatReply:
    message: str
    model: str
    summary: str | None = None
    summary_updated: bool = False
    usage_tokens: int | None = None
    transactions: list[dict[str, Any]] | None = None
