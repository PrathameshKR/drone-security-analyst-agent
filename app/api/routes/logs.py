from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from app.db.models import AuditLog
from app.db.session import get_db
from app.schemas.audit_log import AuditLogPage, AuditLogRead

router = APIRouter()


@router.get("/logs", response_model=AuditLogPage)
def search_audit_logs(
    session_id: str | None = None,
    correlation_id: str | None = Query(default=None, max_length=64),
    component: str | None = Query(default=None, max_length=48),
    action: str | None = Query(default=None, max_length=96),
    level: str | None = Query(default=None, max_length=16),
    status: str | None = Query(default=None, max_length=24),
    q: str | None = Query(default=None, min_length=1, max_length=200),
    since: datetime | None = None,
    until: datetime | None = None,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> AuditLogPage:
    """Search persisted audit records with bounded filters and pagination."""
    if since is not None and until is not None and since > until:
        raise HTTPException(status_code=422, detail="'since' must be earlier than 'until'")

    filters = []
    if session_id:
        filters.append(AuditLog.session_id == session_id)
    if correlation_id:
        filters.append(AuditLog.correlation_id == correlation_id)
    if component:
        filters.append(AuditLog.component == component)
    if action:
        filters.append(AuditLog.action == action)
    if level:
        filters.append(AuditLog.level == level.upper())
    if status:
        filters.append(AuditLog.status == status)
    if since:
        filters.append(AuditLog.created_at >= since)
    if until:
        filters.append(AuditLog.created_at <= until)
    if q:
        pattern = f"%{q.strip()}%"
        filters.append(
            AuditLog.message.ilike(pattern)
            | AuditLog.action.ilike(pattern)
            | AuditLog.component.ilike(pattern)
            | AuditLog.context_json.ilike(pattern)
        )

    total = db.scalar(
        select(func.count()).select_from(AuditLog).where(*filters)
    ) or 0
    statement = (
        select(AuditLog)
        .where(*filters)
        .order_by(desc(AuditLog.created_at), desc(AuditLog.id))
        .offset(offset)
        .limit(limit)
    )
    records = db.scalars(statement).all()
    return AuditLogPage(
        items=[AuditLogRead.model_validate(record) for record in records],
        total=total,
        limit=limit,
        offset=offset,
    )
