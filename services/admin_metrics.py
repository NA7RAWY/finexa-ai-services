import time
from collections import deque
from threading import Lock
from typing import Any


FINAL_EVENT_TYPES = {"chat_call", "parser_call", "receipt_call", "stt_call"}


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


class AdminMetricsStore:
    def __init__(self, max_events: int = 10000) -> None:
        self._events: deque[dict[str, Any]] = deque(maxlen=max_events)
        self._lock = Lock()

    def record_event(self, event: dict[str, Any]) -> None:
        item = dict(event)
        item.setdefault("ts", time.time())
        item.setdefault("service", "unknown")
        item.setdefault("event_type", "service_call")
        item.setdefault("request_id", "")
        item.setdefault("status", "error")
        item.setdefault("duration_ms", _to_float(item.get("total_ms", 0.0)))
        item["duration_ms"] = _to_float(item.get("duration_ms", item.get("total_ms", 0.0)))
        item.setdefault("error_code", None)
        item.setdefault("model", None)
        with self._lock:
            self._events.append(item)

    def get_recent_events(
        self,
        limit: int = 200,
        service: str = "all",
        event_type: str | None = None,
    ) -> list[dict[str, Any]]:
        with self._lock:
            events = list(self._events)
        events = self._filter(events, service=service, event_type=event_type)
        return events[-max(limit, 0) :]

    def get_summary(
        self,
        time_range_minutes: int = 60,
        service: str = "all",
        event_type: str | None = None,
    ) -> dict[str, Any]:
        cutoff = time.time() - max(time_range_minutes, 0) * 60
        with self._lock:
            events = [e for e in self._events if _to_float(e.get("ts", 0.0)) >= cutoff]

        selected_event_type = event_type or None
        events = self._filter(events, service=service, event_type=selected_event_type)
        if selected_event_type is None:
            events = [e for e in events if e.get("event_type") in FINAL_EVENT_TYPES]

        total = len(events)
        success = sum(1 for e in events if e.get("status") == "success")
        errors = total - success
        durations = sorted(_to_float(e.get("duration_ms", e.get("total_ms", 0.0))) for e in events)
        avg_duration_ms = sum(durations) / total if total else 0.0
        p95_duration_ms = 0.0
        if durations:
            p95_duration_ms = durations[int((len(durations) - 1) * 0.95)]

        return {
            "service": service,
            "time_range_minutes": time_range_minutes,
            "total": total,
            "success": success,
            "errors": errors,
            "avg_duration_ms": round(avg_duration_ms, 2),
            "p95_duration_ms": round(p95_duration_ms, 2),
        }

    def reset_metrics(self) -> None:
        with self._lock:
            self._events.clear()

    def list_recent_events(
        self,
        limit: int,
        service: str = "all",
        event_type: str | None = None,
    ) -> list[dict[str, Any]]:
        return self.get_recent_events(limit=limit, service=service, event_type=event_type)

    @staticmethod
    def _filter(
        events: list[dict[str, Any]],
        service: str = "all",
        event_type: str | None = None,
    ) -> list[dict[str, Any]]:
        if service != "all":
            events = [e for e in events if e.get("service") == service]
        if event_type:
            events = [e for e in events if e.get("event_type") == event_type]
        return events


_STORE = AdminMetricsStore()


def get_admin_metrics_store() -> AdminMetricsStore:
    return _STORE
