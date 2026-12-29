from collections.abc import Generator
from pathlib import Path

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import settings
from app.core.observability import log_event
from app.db.base import Base


def _database_url() -> str:
    url = settings.database_url or "sqlite:///./data/agent.db"
    if url.startswith("postgres://"):
        return url.replace("postgres://", "postgresql+psycopg://", 1)
    if url.startswith("postgresql://"):
        return url.replace("postgresql://", "postgresql+psycopg://", 1)
    return url


if not settings.database_url:
    Path("./data").mkdir(parents=True, exist_ok=True)

_engine_kwargs: dict[str, object] = {"pool_pre_ping": True}
if _database_url().startswith("sqlite:"):
    _engine_kwargs["connect_args"] = {"check_same_thread": False}

engine = create_engine(_database_url(), **_engine_kwargs)
SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
    expire_on_commit=False,
)


def init_db() -> None:
    # Import models so their tables are registered with SQLAlchemy metadata.
    from app.db import models  # noqa: F401

    Base.metadata.create_all(bind=engine)

    # Lightweight compatibility migration for local SQLite and PostgreSQL
    # databases created before semantic telemetry checkpoints were introduced.
    telemetry_columns = {
        column["name"]
        for column in inspect(engine).get_columns("telemetry_samples")
    }
    if "location_label" not in telemetry_columns:
        with engine.begin() as connection:
            connection.execute(
                text("ALTER TABLE telemetry_samples ADD COLUMN location_label VARCHAR(80)")
            )

    # create_all skips indexes when a table already exists; create declared
    # indexes explicitly so existing local databases gain the new query paths.
    for table in Base.metadata.tables.values():
        for index in table.indexes:
            index.create(bind=engine, checkfirst=True)

    # Backfill frame/object search rows for sessions processed before this index
    # existed. The per-frame index state makes this operation idempotent.
    from app.services.video.frame_index import backfill_frame_object_index

    with SessionLocal() as db:
        backfill_result = backfill_frame_object_index(db)

    log_event(
        "frame_index.backfill.completed",
        "Legacy frame/object index backfill completed",
        **backfill_result,
    )


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
