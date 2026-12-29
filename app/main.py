import logging
import re
import time
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.events import router as events_router
from app.api.routes.agent import router as agent_router
from app.api.routes.health import router as health_router
from app.api.routes.logs import router as logs_router
from app.api.routes.sessions import router as sessions_router
from app.api.routes.system import router as system_router
from app.api.routes.videos import router as videos_router
from app.core.config import settings
from app.db.session import init_db
from app.core.observability import (
    bind_correlation_id,
    configure_logging,
    log_event,
    reset_correlation_id,
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


configure_logging(settings.log_level)

app = FastAPI(
    title=settings.app_name,
    version="0.2.0",
    description=(
        "CPU-first drone surveillance replay analysis API. "
        "Includes a video library, isolated surveillance sessions, "
        "and 1 FPS replay frame indexing."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in settings.cors_origins.split(",")
        if origin.strip()
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_router, tags=["health"])
app.include_router(system_router, prefix="/api/v1", tags=["system"])
app.include_router(videos_router, prefix="/api/v1", tags=["video library"])
app.include_router(sessions_router, prefix="/api/v1", tags=["surveillance sessions"])
app.include_router(events_router, prefix="/api/v1", tags=["security events"])
app.include_router(logs_router, prefix="/api/v1", tags=["audit logs"])
app.include_router(agent_router, prefix="/api/v1", tags=["AI analyst"])


@app.middleware("http")
async def request_observability(request: Request, call_next):
    supplied_id = request.headers.get("X-Correlation-ID", "").strip()
    valid_id = (
        supplied_id
        if supplied_id and len(supplied_id) <= 64 and re.fullmatch(r"[A-Za-z0-9_.:-]+", supplied_id)
        else str(uuid4())
    )
    token = bind_correlation_id(valid_id)
    started = time.perf_counter()
    try:
        response = await call_next(request)
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        response.headers["X-Correlation-ID"] = valid_id
        log_event(
            "http.request.completed",
            "HTTP request completed",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            duration_ms=duration_ms,
        )
        return response
    except Exception as exc:
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        log_event(
            "http.request.failed",
            "HTTP request failed",
            level=logging.ERROR,
            method=request.method,
            path=request.url.path,
            error_type=type(exc).__name__,
            duration_ms=duration_ms,
        )
        raise
    finally:
        reset_correlation_id(token)


@app.get("/", tags=["root"])
def root() -> dict[str, str]:
    return {
        "name": settings.app_name,
        "status": "running",
        "docs": "/docs",
    }
