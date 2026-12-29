import json
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field, ValidationError, model_validator
from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.observability import log_event
from app.db.models import (
    AuditLog,
    FrameObject,
    FrameRecord,
    RestrictedZone,
    SecurityEvent,
    SurveillanceSession,
    TelemetrySample,
    VideoAsset,
)
from app.services.tracking.history import aggregate_track_histories
from app.services.video.frame_index import search_frame_evidence


class EmptyArgs(BaseModel):
    pass


class SearchSessionsArgs(BaseModel):
    status: Literal["created", "queued", "processing", "completed", "failed"] | None = None
    video_id: str | None = Field(default=None, max_length=36)
    created_after: datetime | None = None
    created_before: datetime | None = None
    limit: int = Field(default=20, ge=1, le=100)


class SearchEventsArgs(BaseModel):
    session_id: str | None = Field(default=None, max_length=36)
    event_type: str | None = Field(default=None, max_length=48)
    severity: Literal["low", "medium", "high"] | None = None
    track_id: int | None = Field(default=None, ge=1)
    min_video_timestamp_seconds: float | None = Field(default=None, ge=0)
    max_video_timestamp_seconds: float | None = Field(default=None, ge=0)
    limit: int = Field(default=20, ge=1, le=100)


class GetTelemetryArgs(BaseModel):
    session_id: str = Field(min_length=1, max_length=36)
    timestamp_seconds: float | None = Field(default=None, ge=0)
    tolerance_seconds: float = Field(default=1.0, ge=0, le=60)
    start_seconds: float | None = Field(default=None, ge=0)
    end_seconds: float | None = Field(default=None, ge=0)
    limit: int = Field(default=200, ge=1, le=1000)

    @model_validator(mode="after")
    def validate_time_filters(self):
        if self.timestamp_seconds is not None and (
            self.start_seconds is not None or self.end_seconds is not None
        ):
            raise ValueError(
                "Use timestamp_seconds or a start_seconds/end_seconds range, not both"
            )
        if (
            self.start_seconds is not None
            and self.end_seconds is not None
            and self.start_seconds > self.end_seconds
        ):
            raise ValueError("start_seconds must be less than or equal to end_seconds")
        return self


class SearchFramesArgs(BaseModel):
    session_id: str | None = Field(default=None, max_length=36)
    video_id: str | None = Field(default=None, max_length=36)
    start_seconds: float | None = Field(default=None, ge=0)
    end_seconds: float | None = Field(default=None, ge=0)
    timestamp_seconds: float | None = Field(default=None, ge=0)
    tolerance_seconds: float = Field(default=0.5, ge=0, le=30)
    object_label: str | None = Field(
        default=None,
        min_length=1,
        max_length=80,
        description="Exact detected object label such as person, car, or motorcycle.",
    )
    class_id: int | None = Field(default=None, ge=0, le=79)
    track_id: int | None = Field(default=None, ge=1)
    min_confidence: float | None = Field(default=None, ge=0, le=1)
    limit: int = Field(default=30, ge=1, le=100)

    @model_validator(mode="after")
    def validate_time_filters(self):
        if self.timestamp_seconds is not None and (
            self.start_seconds is not None or self.end_seconds is not None
        ):
            raise ValueError(
                "Use timestamp_seconds or a start_seconds/end_seconds range, not both"
            )
        if (
            self.start_seconds is not None
            and self.end_seconds is not None
            and self.start_seconds > self.end_seconds
        ):
            raise ValueError("start_seconds must be less than or equal to end_seconds")
        return self


class SearchTracksArgs(BaseModel):
    session_id: str = Field(min_length=1, max_length=36)
    label: str | None = Field(default=None, max_length=80)
    min_observations: int = Field(default=1, ge=1, le=10000)
    limit: int = Field(default=50, ge=1, le=100)


class GetTrackHistoryArgs(BaseModel):
    session_id: str = Field(min_length=1, max_length=36)
    track_id: int = Field(ge=1)
    observations_limit: int = Field(default=200, ge=1, le=1000)


class GetFrameEvidenceArgs(BaseModel):
    session_id: str = Field(min_length=1, max_length=36)
    frame_index: int = Field(ge=0)


class GetVideoTimelineArgs(BaseModel):
    session_id: str = Field(min_length=1, max_length=36)
    frames_limit: int = Field(default=200, ge=1, le=300)


class GetZoneConfigurationArgs(BaseModel):
    session_id: str = Field(min_length=1, max_length=36)


@dataclass
class ToolCallBudget:
    """Per-investigation cap shared across all Gemini tool calls."""

    max_calls: int = 6
    calls_used: int = 0

    def consume(self) -> bool:
        if self.calls_used >= self.max_calls:
            return False
        self.calls_used += 1
        return True


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[Session, BaseModel], dict[str, Any]]
    read_only: bool = True
    requires_confirmation: bool = False

    def declaration(self) -> dict[str, Any]:
        schema = _normalize_function_schema(self.args_model.model_json_schema())
        return {
            "name": self.name,
            "description": self.description,
            "parameters": schema,
        }


def _normalize_function_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Reduce Pydantic JSON Schema to the portable Gemini function schema subset."""
    if "anyOf" in schema:
        choices = [item for item in schema["anyOf"] if item.get("type") != "null"]
        if len(choices) == 1:
            return _normalize_function_schema(choices[0])

    normalized: dict[str, Any] = {}
    for key in ("type", "description", "enum", "required"):
        if key in schema:
            normalized[key] = schema[key]
    if "properties" in schema:
        normalized["properties"] = {
            name: _normalize_function_schema(value)
            for name, value in schema["properties"].items()
        }
    if "items" in schema:
        normalized["items"] = _normalize_function_schema(schema["items"])
    return normalized


def _session_or_error(db: Session, session_id: str) -> SurveillanceSession:
    session = db.get(SurveillanceSession, session_id)
    if session is None:
        raise ValueError(f"Surveillance session '{session_id}' was not found")
    return session


def _decode_json(value: str | None, fallback: Any) -> Any:
    try:
        return json.loads(value or "")
    except (TypeError, json.JSONDecodeError):
        return fallback


def _get_system_status(db: Session, _: BaseModel) -> dict[str, Any]:
    return {
        "service": settings.app_name,
        "environment": settings.app_env,
        "database_backend": db.get_bind().dialect.name,
        "model_configured": bool(settings.model_path),
        "gemini_configured": bool(settings.gemini_api_key),
        "counts": {
            "videos": db.scalar(select(func.count()).select_from(VideoAsset)) or 0,
            "sessions": db.scalar(select(func.count()).select_from(SurveillanceSession)) or 0,
            "security_events": db.scalar(select(func.count()).select_from(SecurityEvent)) or 0,
            "audit_records": db.scalar(select(func.count()).select_from(AuditLog)) or 0,
        },
    }


def _search_sessions(db: Session, args: BaseModel) -> dict[str, Any]:
    params = SearchSessionsArgs.model_validate(args)
    statement = (
        select(SurveillanceSession, VideoAsset.original_filename)
        .join(VideoAsset, SurveillanceSession.video_id == VideoAsset.id)
        .order_by(desc(SurveillanceSession.created_at))
        .limit(params.limit)
    )
    if params.status:
        statement = statement.where(SurveillanceSession.status == params.status)
    if params.video_id:
        statement = statement.where(SurveillanceSession.video_id == params.video_id)
    if params.created_after:
        statement = statement.where(SurveillanceSession.created_at >= params.created_after)
    if params.created_before:
        statement = statement.where(SurveillanceSession.created_at <= params.created_before)

    rows = db.execute(statement).all()
    return {
        "count": len(rows),
        "sessions": [
            {
                "session_id": session.id,
                "video_id": session.video_id,
                "video_filename": filename,
                "status": session.status,
                "sampled_frames_count": session.sampled_frames_count,
                "detections_count": session.detections_count,
                "detector_enabled": session.detector_enabled,
                "created_at": session.created_at.isoformat(),
                "started_at": session.started_at.isoformat() if session.started_at else None,
                "completed_at": session.completed_at.isoformat() if session.completed_at else None,
            }
            for session, filename in rows
        ],
    }


def _search_events(db: Session, args: BaseModel) -> dict[str, Any]:
    params = SearchEventsArgs.model_validate(args)
    statement = (
        select(SecurityEvent, RestrictedZone.name)
        .join(RestrictedZone, SecurityEvent.zone_id == RestrictedZone.id)
        .order_by(desc(SecurityEvent.entry_timestamp_seconds))
        .limit(params.limit)
    )
    if params.session_id:
        statement = statement.where(SecurityEvent.session_id == params.session_id)
    if params.event_type:
        statement = statement.where(SecurityEvent.event_type == params.event_type)
    if params.severity:
        statement = statement.where(SecurityEvent.severity == params.severity)
    if params.track_id is not None:
        statement = statement.where(SecurityEvent.track_id == params.track_id)
    if params.min_video_timestamp_seconds is not None:
        statement = statement.where(
            SecurityEvent.entry_timestamp_seconds >= params.min_video_timestamp_seconds
        )
    if params.max_video_timestamp_seconds is not None:
        statement = statement.where(
            SecurityEvent.entry_timestamp_seconds <= params.max_video_timestamp_seconds
        )

    rows = db.execute(statement).all()
    event_results = []
    for event, zone_name in rows:
        telemetry = db.scalar(
            select(TelemetrySample)
            .where(TelemetrySample.session_id == event.session_id)
            .order_by(
                func.abs(
                    TelemetrySample.video_timestamp_seconds
                    - event.entry_timestamp_seconds
                )
            )
            .limit(1)
        )
        event_results.append({
                "event_id": event.id,
                "event_type": event.event_type,
                "severity": event.severity,
                "session_id": event.session_id,
                "zone_id": event.zone_id,
                "zone_name": zone_name,
                "track_id": event.track_id,
                "entry_frame_index": event.entry_frame_index,
                "video_timestamp_seconds": event.entry_timestamp_seconds,
                "observed_label": event.observed_label,
                "consensus_label": event.consensus_label,
                "confidence": event.confidence,
                "telemetry_context": None if telemetry is None else {
                    "location_label": telemetry.location_label,
                    "latitude": telemetry.latitude,
                    "longitude": telemetry.longitude,
                    "altitude_m": telemetry.altitude_m,
                    "speed_mps": telemetry.speed_mps,
                    "heading_degrees": telemetry.heading_degrees,
                    "source": telemetry.source,
                    "video_timestamp_seconds": telemetry.video_timestamp_seconds,
                },
                "evidence_url": (
                    f"/api/v1/sessions/{event.session_id}/frames/"
                    f"{event.entry_frame_index}/thumbnail"
                ),
            })
    return {
        "count": len(event_results),
        "events": event_results,
    }


def _get_telemetry(db: Session, args: BaseModel) -> dict[str, Any]:
    params = GetTelemetryArgs.model_validate(args)
    _session_or_error(db, params.session_id)

    statement = select(TelemetrySample).where(
        TelemetrySample.session_id == params.session_id
    )
    if params.timestamp_seconds is not None:
        statement = statement.where(
            TelemetrySample.video_timestamp_seconds
            >= max(0.0, params.timestamp_seconds - params.tolerance_seconds),
            TelemetrySample.video_timestamp_seconds
            <= params.timestamp_seconds + params.tolerance_seconds,
        )
    if params.start_seconds is not None:
        statement = statement.where(
            TelemetrySample.video_timestamp_seconds >= params.start_seconds
        )
    if params.end_seconds is not None:
        statement = statement.where(
            TelemetrySample.video_timestamp_seconds <= params.end_seconds
        )

    samples = db.scalars(
        statement.order_by(TelemetrySample.video_timestamp_seconds).limit(params.limit)
    ).all()
    return {
        "session_id": params.session_id,
        "count": len(samples),
        "source": samples[0].source if samples else None,
        "time_basis": "video-relative seconds",
        "samples": [
            {
                "video_timestamp_seconds": sample.video_timestamp_seconds,
                "latitude": sample.latitude,
                "longitude": sample.longitude,
                "altitude_m": sample.altitude_m,
                "speed_mps": sample.speed_mps,
                "heading_degrees": sample.heading_degrees,
                "location_label": sample.location_label,
                "source": sample.source,
            }
            for sample in samples
        ],
    }


def _search_frames(db: Session, args: BaseModel) -> dict[str, Any]:
    params = SearchFramesArgs.model_validate(args)
    result = search_frame_evidence(
        db,
        session_id=params.session_id,
        video_id=params.video_id,
        start_seconds=params.start_seconds,
        end_seconds=params.end_seconds,
        timestamp_seconds=params.timestamp_seconds,
        tolerance_seconds=params.tolerance_seconds,
        object_label=params.object_label,
        class_id=params.class_id,
        track_id=params.track_id,
        min_confidence=params.min_confidence,
        limit=params.limit,
        offset=0,
    )
    for frame in result["items"]:
        telemetry = db.scalar(
            select(TelemetrySample)
            .where(TelemetrySample.session_id == frame["session_id"])
            .order_by(
                func.abs(
                    TelemetrySample.video_timestamp_seconds
                    - frame["video_timestamp_seconds"]
                )
            )
            .limit(1)
        )
        frame["telemetry_context"] = None if telemetry is None else {
            "video_timestamp_seconds": telemetry.video_timestamp_seconds,
            "location_label": telemetry.location_label,
            "latitude": telemetry.latitude,
            "longitude": telemetry.longitude,
            "altitude_m": telemetry.altitude_m,
            "speed_mps": telemetry.speed_mps,
            "heading_degrees": telemetry.heading_degrees,
            "source": telemetry.source,
        }
    return result


def _load_histories(db: Session, session_id: str) -> list[dict[str, Any]]:
    _session_or_error(db, session_id)
    records = db.scalars(
        select(FrameRecord)
        .where(FrameRecord.session_id == session_id)
        .order_by(FrameRecord.video_timestamp_seconds)
    ).all()
    return aggregate_track_histories(records)


def _search_tracks(db: Session, args: BaseModel) -> dict[str, Any]:
    params = SearchTracksArgs.model_validate(args)
    tracks = _load_histories(db, params.session_id)
    label_filter = params.label.casefold() if params.label else None
    matches = []
    for track in tracks:
        if track["observation_count"] < params.min_observations:
            continue
        labels = set(track["raw_class_counts"])
        if track.get("consensus_label"):
            labels.add(track["consensus_label"])
        if label_filter and not any(label_filter in label.casefold() for label in labels):
            continue
        matches.append({
            key: value for key, value in track.items() if key != "observations"
        })
    return {"count": len(matches[:params.limit]), "tracks": matches[:params.limit]}


def _get_track_history(db: Session, args: BaseModel) -> dict[str, Any]:
    params = GetTrackHistoryArgs.model_validate(args)
    tracks = _load_histories(db, params.session_id)
    for track in tracks:
        if track["track_id"] == params.track_id:
            observations = track["observations"]
            return {
                **{key: value for key, value in track.items() if key != "observations"},
                "observations_total": len(observations),
                "observations": observations[-params.observations_limit:],
                "observations_truncated": len(observations) > params.observations_limit,
            }
    raise ValueError(
        f"Track '{params.track_id}' was not found in session '{params.session_id}'"
    )


def _get_frame_evidence(db: Session, args: BaseModel) -> dict[str, Any]:
    params = GetFrameEvidenceArgs.model_validate(args)
    _session_or_error(db, params.session_id)
    record = db.scalar(
        select(FrameRecord).where(
            FrameRecord.session_id == params.session_id,
            FrameRecord.frame_index == params.frame_index,
        )
    )
    if record is None:
        raise ValueError(
            f"Frame '{params.frame_index}' was not found in session '{params.session_id}'"
        )
    detections = _decode_json(record.detections_json, [])
    telemetry = db.scalar(
        select(TelemetrySample)
        .where(TelemetrySample.session_id == params.session_id)
        .order_by(
            func.abs(
                TelemetrySample.video_timestamp_seconds
                - record.video_timestamp_seconds
            )
        )
        .limit(1)
    )
    telemetry_context = None
    if telemetry is not None:
        telemetry_context = {
            "video_timestamp_seconds": telemetry.video_timestamp_seconds,
            "location_label": telemetry.location_label,
            "latitude": telemetry.latitude,
            "longitude": telemetry.longitude,
            "altitude_m": telemetry.altitude_m,
            "speed_mps": telemetry.speed_mps,
            "heading_degrees": telemetry.heading_degrees,
            "source": telemetry.source,
            "time_basis": "video-relative seconds",
        }
    return {
        "session_id": params.session_id,
        "frame_index": record.frame_index,
        "video_timestamp_seconds": record.video_timestamp_seconds,
        "telemetry_context": telemetry_context,
        "detection_count": len(detections) if isinstance(detections, list) else 0,
        "detections": detections if isinstance(detections, list) else [],
        "thumbnail_url": (
            f"/api/v1/sessions/{params.session_id}/frames/"
            f"{record.frame_index}/thumbnail"
            if record.thumbnail_relative_path
            else None
        ),
    }


def _get_video_timeline(db: Session, args: BaseModel) -> dict[str, Any]:
    params = GetVideoTimelineArgs.model_validate(args)
    session = _session_or_error(db, params.session_id)
    frames = db.scalars(
        select(FrameRecord)
        .where(FrameRecord.session_id == params.session_id)
        .order_by(FrameRecord.video_timestamp_seconds)
        .limit(params.frames_limit)
    ).all()
    events = db.scalars(
        select(SecurityEvent)
        .where(SecurityEvent.session_id == params.session_id)
        .order_by(SecurityEvent.entry_timestamp_seconds)
        .limit(300)
    ).all()
    frame_results = []
    for frame in frames:
        telemetry = db.scalar(
            select(TelemetrySample)
            .where(TelemetrySample.session_id == session.id)
            .order_by(
                func.abs(
                    TelemetrySample.video_timestamp_seconds
                    - frame.video_timestamp_seconds
                )
            )
            .limit(1)
        )
        frame_results.append({
            "frame_index": frame.frame_index,
            "video_timestamp_seconds": frame.video_timestamp_seconds,
            "detection_count": len(_decode_json(frame.detections_json, [])),
            "telemetry_context": None if telemetry is None else {
                "location_label": telemetry.location_label,
                "latitude": telemetry.latitude,
                "longitude": telemetry.longitude,
                "altitude_m": telemetry.altitude_m,
                "speed_mps": telemetry.speed_mps,
                "heading_degrees": telemetry.heading_degrees,
                "source": telemetry.source,
                "video_timestamp_seconds": telemetry.video_timestamp_seconds,
            },
            "thumbnail_url": (
                f"/api/v1/sessions/{session.id}/frames/"
                f"{frame.frame_index}/thumbnail"
                if frame.thumbnail_relative_path
                else None
            ),
        })
    return {
        "session_id": session.id,
        "status": session.status,
        "sample_interval_seconds": session.sample_interval_seconds,
        "sampled_frames_count": session.sampled_frames_count,
        "frames_returned": len(frames),
        "frames": frame_results,
        "events": [
            {
                "event_id": event.id,
                "track_id": event.track_id,
                "event_type": event.event_type,
                "severity": event.severity,
                "frame_index": event.entry_frame_index,
                "video_timestamp_seconds": event.entry_timestamp_seconds,
            }
            for event in events
        ],
    }


def _get_zone_configuration(db: Session, args: BaseModel) -> dict[str, Any]:
    params = GetZoneConfigurationArgs.model_validate(args)
    _session_or_error(db, params.session_id)
    zones = db.scalars(
        select(RestrictedZone)
        .where(RestrictedZone.session_id == params.session_id)
        .order_by(RestrictedZone.created_at)
    ).all()
    return {
        "session_id": params.session_id,
        "count": len(zones),
        "zones": [
            {
                "zone_id": zone.id,
                "name": zone.name,
                "polygon": _decode_json(zone.polygon_json, []),
                "monitored_class_ids": _decode_json(zone.monitored_class_ids_json, []),
                "severity": zone.severity,
                "enabled": zone.enabled,
            }
            for zone in zones
        ],
    }


class AgentToolRegistry:
    """Allowlisted, schema-validated tools for evidence-grounded investigations."""

    def __init__(self) -> None:
        self._tools = {
            "get_system_status": ToolSpec(
                "get_system_status",
                "Return service configuration and aggregate database counts.",
                EmptyArgs,
                _get_system_status,
            ),
            "search_sessions": ToolSpec(
                "search_sessions",
                "Find surveillance sessions by state, source video, or creation time.",
                SearchSessionsArgs,
                _search_sessions,
            ),
            "search_events": ToolSpec(
                "search_events",
                "Find recorded security events and return frame-level evidence anchors with nearest time-matched telemetry/property checkpoint context when available.",
                SearchEventsArgs,
                _search_events,
            ),
            "get_telemetry": ToolSpec(
                "get_telemetry",
                "Retrieve simulated or imported drone telemetry synchronized to a surveillance session. Filter by video-relative timestamp or range. Returns GPS-style position, named property checkpoint, altitude, speed, heading and source.",
                GetTelemetryArgs,
                _get_telemetry,
            ),
            "search_frames": ToolSpec(
                "search_frames",
                "Search sampled frame evidence by video-relative timestamp, time range, object label/class, or track ID. Returns frame indexes, detections, evidence thumbnails, and nearest timestamp-matched drone telemetry/property checkpoint context when available.",
                SearchFramesArgs,
                _search_frames,
            ),
            "search_tracks": ToolSpec(
                "search_tracks",
                "Find tracked objects in a session by label and minimum observation count.",
                SearchTracksArgs,
                _search_tracks,
            ),
            "get_track_history": ToolSpec(
                "get_track_history",
                "Retrieve chronological observations for one tracked object.",
                GetTrackHistoryArgs,
                _get_track_history,
            ),
            "get_frame_evidence": ToolSpec(
                "get_frame_evidence",
                "Retrieve detections, the evidence thumbnail, and nearest timestamp-matched drone telemetry/location context for one sampled frame.",
                GetFrameEvidenceArgs,
                _get_frame_evidence,
            ),
            "get_video_timeline": ToolSpec(
                "get_video_timeline",
                "Return sampled frame timestamps, nearest time-matched simulated drone telemetry/property checkpoint context, and security-event markers for a session.",
                GetVideoTimelineArgs,
                _get_video_timeline,
            ),
            "get_zone_configuration": ToolSpec(
                "get_zone_configuration",
                "Return configured restricted-zone polygons and monitored object classes.",
                GetZoneConfigurationArgs,
                _get_zone_configuration,
            ),
        }

    @property
    def max_tool_calls_per_investigation(self) -> int:
        return 6

    def list_declarations(self) -> list[dict[str, Any]]:
        return [tool.declaration() for tool in self._tools.values()]

    def describe_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "read_only": tool.read_only,
                "requires_confirmation": tool.requires_confirmation,
            }
            for tool in self._tools.values()
        ]

    def execute(
        self,
        db: Session,
        tool_name: str,
        arguments: dict[str, Any] | None,
        *,
        budget: ToolCallBudget,
        session_scope: str | None = None,
    ) -> dict[str, Any]:
        if not budget.consume():
            log_event(
                "agent.tool.budget_exhausted",
                "Agent tool-call budget exhausted",
                level=logging.WARNING,
                tool_name=tool_name,
                max_calls=budget.max_calls,
            )
            return {
                "ok": False,
                "tool_name": tool_name,
                "error": "tool_call_budget_exhausted",
                "message": f"Maximum of {budget.max_calls} tool calls reached",
            }

        tool = self._tools.get(tool_name)
        if tool is None:
            return {
                "ok": False,
                "tool_name": tool_name,
                "error": "unknown_tool",
                "message": "The requested tool is not registered",
            }

        scoped_arguments = dict(arguments or {})
        if session_scope:
            if "session_id" in tool.args_model.model_fields:
                scoped_arguments["session_id"] = session_scope
            elif tool_name == "search_sessions":
                return {
                    "ok": False,
                    "tool_name": tool_name,
                    "error": "session_scope_enforced",
                    "message": "This query is restricted to the selected session",
                }

        try:
            validated_args = tool.args_model.model_validate(scoped_arguments)
        except ValidationError as exc:
            return {
                "ok": False,
                "tool_name": tool_name,
                "error": "invalid_arguments",
                "details": [
                    {"path": ".".join(str(part) for part in item["loc"]), "message": item["msg"]}
                    for item in exc.errors()
                ],
            }

        try:
            result = tool.handler(db, validated_args)
            log_event(
                "agent.tool.completed",
                "Agent tool executed",
                tool_name=tool_name,
                read_only=tool.read_only,
                calls_used=budget.calls_used,
            )
            return {"ok": True, "tool_name": tool_name, "result": result}
        except ValueError as exc:
            return {
                "ok": False,
                "tool_name": tool_name,
                "error": "not_found_or_invalid_state",
                "message": str(exc),
            }
        except Exception as exc:
            log_event(
                "agent.tool.failed",
                "Agent tool execution failed",
                level=logging.ERROR,
                tool_name=tool_name,
                error_type=type(exc).__name__,
            )
            return {
                "ok": False,
                "tool_name": tool_name,
                "error": "tool_execution_failed",
                "message": "The tool could not complete the requested lookup",
            }


tool_registry = AgentToolRegistry()
