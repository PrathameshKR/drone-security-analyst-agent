from fastapi import APIRouter

from app.core.config import settings

router = APIRouter()


@router.get("/system")
def system_info() -> dict[str, object]:
    return {
        "runtime": "cpu",
        "replay_sample_interval_seconds": settings.frame_sample_interval_seconds,
        "detector": {
            "backend": "opencv_dnn",
            "model_configured": bool(settings.model_path),
        },
        "agent": {
            "provider": "gemini",
            "configured": bool(settings.gemini_api_key),
            "implementation_status": "planned",
        },
        "database": {
            "configured": bool(settings.database_url),
            "implementation_status": "planned",
        },
    }
