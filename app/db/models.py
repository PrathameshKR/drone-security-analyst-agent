from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class VideoAsset(Base):
    __tablename__ = "video_assets"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    stored_filename: Mapped[str] = mapped_column(String(255), nullable=False, unique=True)
    relative_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    content_type: Mapped[str | None] = mapped_column(String(128), nullable=True)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    duration_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    fps: Mapped[float] = mapped_column(Float, nullable=False)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    frame_count: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    sessions: Mapped[list["SurveillanceSession"]] = relationship(
        back_populates="video", cascade="all, delete-orphan"
    )


class SurveillanceSession(Base):
    __tablename__ = "surveillance_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    video_id: Mapped[str] = mapped_column(
        ForeignKey("video_assets.id", ondelete="CASCADE"), index=True
    )
    status: Mapped[str] = mapped_column(String(24), default="created", nullable=False)
    sample_interval_seconds: Mapped[int] = mapped_column(Integer, nullable=False)
    sampled_frames_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    detections_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    detector_enabled: Mapped[bool] = mapped_column(default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    error_message: Mapped[str | None] = mapped_column(Text)

    video: Mapped["VideoAsset"] = relationship(back_populates="sessions")
    frames: Mapped[list["FrameRecord"]] = relationship(
        back_populates="session", cascade="all, delete-orphan"
    )


class VideoRestrictedZone(Base):
    """Reusable polygon template attached to a source video before analysis."""

    __tablename__ = "video_restricted_zones"
    __table_args__ = (
        Index("ix_video_restricted_zones_video_created", "video_id", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    video_id: Mapped[str] = mapped_column(
        ForeignKey("video_assets.id", ondelete="CASCADE"), nullable=False, index=True
    )
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    polygon_json: Mapped[str] = mapped_column(Text, nullable=False)
    monitored_class_ids_json: Mapped[str] = mapped_column(
        Text, default="[0, 1, 2, 3, 5, 7]", nullable=False
    )
    severity: Mapped[str] = mapped_column(String(16), default="high", nullable=False)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )


class VideoAnalysisSummary(Base):
    """One concise Gemini-generated scene summary for a completed replay session."""

    __tablename__ = "video_analysis_summaries"

    session_id: Mapped[str] = mapped_column(
        ForeignKey("surveillance_sessions.id", ondelete="CASCADE"),
        primary_key=True,
    )
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(24), default="pending", nullable=False)
    model: Mapped[str | None] = mapped_column(String(120), nullable=True)
    source_frames_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    generated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )


class TelemetrySample(Base):
    """Simulated or imported drone telemetry synchronized to video-relative time."""

    __tablename__ = "telemetry_samples"
    __table_args__ = (
        UniqueConstraint(
            "session_id",
            "video_timestamp_seconds",
            name="uq_session_telemetry_timestamp",
        ),
        Index(
            "ix_telemetry_session_timestamp",
            "session_id",
            "video_timestamp_seconds",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(
        ForeignKey("surveillance_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    video_timestamp_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    altitude_m: Mapped[float] = mapped_column(Float, nullable=False)
    speed_mps: Mapped[float] = mapped_column(Float, nullable=False)
    heading_degrees: Mapped[float] = mapped_column(Float, nullable=False)
    location_label: Mapped[str | None] = mapped_column(String(80), nullable=True)
    source: Mapped[str] = mapped_column(String(24), default="simulated", nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )



class FrameRecord(Base):
    __tablename__ = "frame_records"
    __table_args__ = (
        UniqueConstraint("session_id", "frame_index", name="uq_session_frame_index"),
        Index("ix_frame_session_timestamp", "session_id", "video_timestamp_seconds"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(
        ForeignKey("surveillance_sessions.id", ondelete="CASCADE"), index=True
    )
    frame_index: Mapped[int] = mapped_column(Integer, nullable=False)
    video_timestamp_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    thumbnail_relative_path: Mapped[str | None] = mapped_column(String(1024))
    detections_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)

    session: Mapped["SurveillanceSession"] = relationship(back_populates="frames")



class FrameObject(Base):
    """One searchable object observation associated with a sampled video frame."""

    __tablename__ = "frame_objects"
    __table_args__ = (
        UniqueConstraint(
            "frame_record_id",
            "detection_index",
            name="uq_frame_object_detection_index",
        ),
        Index(
            "ix_frame_objects_session_time",
            "session_id",
            "video_timestamp_seconds",
        ),
        Index(
            "ix_frame_objects_session_label_time",
            "session_id",
            "label",
            "video_timestamp_seconds",
        ),
        Index(
            "ix_frame_objects_session_class_time",
            "session_id",
            "class_id",
            "video_timestamp_seconds",
        ),
        Index(
            "ix_frame_objects_session_consensus_time",
            "session_id",
            "consensus_label",
            "video_timestamp_seconds",
        ),
        Index(
            "ix_frame_objects_session_track_time",
            "session_id",
            "track_id",
            "video_timestamp_seconds",
        ),
        Index("ix_frame_objects_track_time", "track_id", "video_timestamp_seconds"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    frame_record_id: Mapped[int] = mapped_column(
        ForeignKey("frame_records.id", ondelete="CASCADE"), nullable=False, index=True
    )
    session_id: Mapped[str] = mapped_column(
        ForeignKey("surveillance_sessions.id", ondelete="CASCADE"), nullable=False
    )
    detection_index: Mapped[int] = mapped_column(Integer, nullable=False)
    frame_index: Mapped[int] = mapped_column(Integer, nullable=False)
    video_timestamp_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    track_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    class_id: Mapped[int] = mapped_column(Integer, nullable=False)
    label: Mapped[str] = mapped_column(String(80), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    x1: Mapped[float] = mapped_column(Float, nullable=False)
    y1: Mapped[float] = mapped_column(Float, nullable=False)
    x2: Mapped[float] = mapped_column(Float, nullable=False)
    y2: Mapped[float] = mapped_column(Float, nullable=False)
    consensus_class_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    consensus_label: Mapped[str | None] = mapped_column(String(80), nullable=True)
    class_consensus: Mapped[float | None] = mapped_column(Float, nullable=True)
    class_consensus_status: Mapped[str | None] = mapped_column(String(16), nullable=True)


class FrameIndexState(Base):
    """Marks a frame as indexed, including frames with zero detections."""

    __tablename__ = "frame_index_states"

    frame_record_id: Mapped[int] = mapped_column(
        ForeignKey("frame_records.id", ondelete="CASCADE"), primary_key=True
    )
    indexed_detection_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    indexed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )



class RestrictedZone(Base):
    __tablename__ = "restricted_zones"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    session_id: Mapped[str] = mapped_column(
        ForeignKey("surveillance_sessions.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    polygon_json: Mapped[str] = mapped_column(Text, nullable=False)
    monitored_class_ids_json: Mapped[str] = mapped_column(
        Text, default="[0, 1, 2, 3, 5, 7]", nullable=False
    )
    severity: Mapped[str] = mapped_column(String(16), default="high", nullable=False)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )


class SecurityEvent(Base):
    __tablename__ = "security_events"
    __table_args__ = (
        UniqueConstraint(
            "zone_id",
            "track_id",
            "entry_frame_index",
            "event_type",
            name="uq_zone_track_entry_event",
        ),
        Index("ix_security_events_session_time", "session_id", "entry_timestamp_seconds"),
        Index("ix_security_events_zone_time", "zone_id", "entry_timestamp_seconds"),
        Index(
            "ix_security_events_session_type_time",
            "session_id",
            "event_type",
            "entry_timestamp_seconds",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(
        ForeignKey("surveillance_sessions.id", ondelete="CASCADE"), index=True
    )
    zone_id: Mapped[str] = mapped_column(
        ForeignKey("restricted_zones.id", ondelete="CASCADE"), index=True
    )
    track_id: Mapped[int] = mapped_column(Integer, nullable=False)
    event_type: Mapped[str] = mapped_column(
        String(48), default="restricted_zone_intrusion", nullable=False
    )
    severity: Mapped[str] = mapped_column(String(16), default="high", nullable=False)
    entry_frame_index: Mapped[int] = mapped_column(Integer, nullable=False)
    entry_timestamp_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    observed_class_id: Mapped[int] = mapped_column(Integer, nullable=False)
    observed_label: Mapped[str] = mapped_column(String(80), nullable=False)
    consensus_class_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    consensus_label: Mapped[str | None] = mapped_column(String(80), nullable=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )



class AuditLog(Base):
    __tablename__ = "audit_logs"
    __table_args__ = (
        Index("ix_audit_session_created", "session_id", "created_at"),
        Index("ix_audit_component_created", "component", "created_at"),
        Index("ix_audit_action_created", "action", "created_at"),
        Index("ix_audit_level_created", "level", "created_at"),
        Index("ix_audit_correlation_id", "correlation_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    correlation_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    session_id: Mapped[str | None] = mapped_column(
        ForeignKey("surveillance_sessions.id", ondelete="SET NULL"),
        nullable=True,
    )
    component: Mapped[str] = mapped_column(String(48), nullable=False)
    action: Mapped[str] = mapped_column(String(96), nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False)
    level: Mapped[str] = mapped_column(String(16), default="INFO", nullable=False)
    message: Mapped[str] = mapped_column(String(500), nullable=False)
    context_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    duration_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
