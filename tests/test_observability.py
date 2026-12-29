import json
import logging

from app.core.observability import (
    JsonLogFormatter,
    bind_correlation_id,
    reset_correlation_id,
)
from app.db.models import AuditLog, FrameRecord, SecurityEvent


def test_json_formatter_includes_correlation_and_event_context():
    token = bind_correlation_id("test-correlation-123")
    try:
        record = logging.LogRecord(
            "drone_agent",
            logging.INFO,
            __file__,
            10,
            "Session started",
            (),
            None,
        )
        record.event_name = "session.processing.started"
        record.structured_context = {"session_id": "session-1"}
        payload = json.loads(JsonLogFormatter().format(record))
    finally:
        reset_correlation_id(token)

    assert payload["level"] == "INFO"
    assert payload["event"] == "session.processing.started"
    assert payload["correlation_id"] == "test-correlation-123"
    assert payload["context"]["session_id"] == "session-1"


def test_query_indexes_are_declared_for_audit_and_evidence():
    audit_indexes = {index.name for index in AuditLog.__table__.indexes}
    frame_indexes = {index.name for index in FrameRecord.__table__.indexes}
    event_indexes = {index.name for index in SecurityEvent.__table__.indexes}

    assert "ix_audit_session_created" in audit_indexes
    assert "ix_audit_component_created" in audit_indexes
    assert "ix_audit_action_created" in audit_indexes
    assert "ix_audit_correlation_id" in audit_indexes
    assert "ix_frame_session_timestamp" in frame_indexes
    assert "ix_security_events_session_time" in event_indexes
    assert "ix_security_events_zone_time" in event_indexes
