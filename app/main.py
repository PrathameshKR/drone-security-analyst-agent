from fastapi import FastAPI

from app.api.routes.health import router as health_router
from app.api.routes.system import router as system_router
from app.core.config import settings

app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description=(
        "CPU-first drone surveillance replay analysis API. "
        "This initial milestone provides health, capability discovery, "
        "and reusable video-processing components."
    ),
)

app.include_router(health_router, tags=["health"])
app.include_router(system_router, prefix="/api/v1", tags=["system"])


@app.get("/", tags=["root"])
def root() -> dict[str, str]:
    return {"name": settings.app_name, "status": "running", "docs": "/docs"}
