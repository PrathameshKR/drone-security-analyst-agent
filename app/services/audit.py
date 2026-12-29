import json
from typing import Any

from sqlalchemy.orm import Session

from app.core.observability import current_correlation_id
from app.db.models import AuditLog


def record_audit(
    db: Session,
    *,
    component: str,
    action: str,
    status: str,
    message: str,
    session_id: str | None = None,
    level: str = "INFO",
    correlation_id: str | None = None,
    duration_ms: float | None = None,
    context: dict[str, Any] | None = None,
) -> AuditLog:
    """Add a searchable, durable audit record to the caller's transaction.

    Keep context to structured operational metadata. Do not pass API keys,
    credentials, raw authorization headers, or other secrets.
    """
    safe_context = context or {}
    context_json = json.dumps(safe_context, default=str, separators=(",", ":"))
    if len(context_json) > 12000:
        context_json = json.dumps(
            {"truncated": True, "preview": context_json[:11500]},
            separators=(",", ":"),
        )

    record = AuditLog(
        correlation_id=correlation_id or current_correlation_id(),
        session_id=session_id,
        component=component[:48],
        action=action[:96],
        status=status[:24],
        level=level[:16].upper(),
        message=message[:500],
        context_json=context_json,
        duration_ms=duration_ms,
    )
    db.add(record)
    return record
