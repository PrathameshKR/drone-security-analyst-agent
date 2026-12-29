import json
import logging
import sys
from contextvars import ContextVar, Token
from datetime import datetime, timezone
from typing import Any

_correlation_id: ContextVar[str | None] = ContextVar(
    "drone_agent_correlation_id", default=None
)


def bind_correlation_id(value: str | None) -> Token:
    return _correlation_id.set(value)


def reset_correlation_id(token: Token) -> None:
    _correlation_id.reset(token)


def current_correlation_id() -> str | None:
    return _correlation_id.get()


class JsonLogFormatter(logging.Formatter):
    """Emit one structured JSON object per application log record."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        event_name = getattr(record, "event_name", None)
        if event_name:
            payload["event"] = event_name

        correlation_id = getattr(record, "correlation_id", None)
        if correlation_id is None:
            correlation_id = current_correlation_id()
        if correlation_id:
            payload["correlation_id"] = correlation_id

        context = getattr(record, "structured_context", None)
        if context:
            payload["context"] = context

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, default=str, separators=(",", ":"))


def configure_logging(level: str = "INFO") -> None:
    """Configure the application logger without duplicating handlers on reload."""
    logger = logging.getLogger("drone_agent")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False

    if not any(getattr(handler, "_drone_agent_json", False) for handler in logger.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonLogFormatter())
        handler._drone_agent_json = True  # type: ignore[attr-defined]
        logger.addHandler(handler)


def log_event(
    event_name: str,
    message: str,
    *,
    level: int = logging.INFO,
    **context: Any,
) -> None:
    """Write a structured operational log; callers should pass metadata, not secrets."""
    logging.getLogger("drone_agent").log(
        level,
        message,
        extra={
            "event_name": event_name,
            "structured_context": context,
        },
    )
