from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes.events import router as events_router
from app.api.routes.health import router as health_router
from app.api.routes.sessions import router as sessions_router
from app.api.routes.system import router as system_router
from app.api.routes.videos import router as videos_router
from app.core.config import settings
from app.db.session import init_db


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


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

app.include_router(health_router, tags=["health"])
app.include_router(system_router, prefix="/api/v1", tags=["system"])
app.include_router(videos_router, prefix="/api/v1", tags=["video library"])
app.include_router(sessions_router, prefix="/api/v1", tags=["surveillance sessions"])
app.include_router(events_router, prefix="/api/v1", tags=["security events"])


@app.get("/", tags=["root"])
def root() -> dict[str, str]:
    return {
        "name": settings.app_name,
        "status": "running",
        "docs": "/docs",
    }
