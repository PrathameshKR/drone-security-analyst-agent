from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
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


class FrameRecord(Base):
    __tablename__ = "frame_records"
    __table_args__ = (
        UniqueConstraint("session_id", "frame_index", name="uq_session_frame_index"),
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
