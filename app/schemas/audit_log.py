from datetime import datetime

from pydantic import BaseModel, ConfigDict


class AuditLogRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    correlation_id: str | None
    session_id: str | None
    component: str
    action: str
    status: str
    level: str
    message: str
    context_json: str
    duration_ms: float | None
    created_at: datetime


class AuditLogPage(BaseModel):
    items: list[AuditLogRead]
    total: int
    limit: int
    offset: int
