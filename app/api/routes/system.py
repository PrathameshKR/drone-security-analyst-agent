from fastapi import APIRouter

from app.core.config import settings

router = APIRouter()


@router.get("/system")
def system_info() -> dict[str, object]:
    return {
        "runtime": "cpu",
        "replay_sample_interval_seconds": settings.frame_sample_interval_seconds,
        "media_root": settings.media_root,
        "detector": {
            "backend": "opencv_dnn",
            "model_configured": bool(settings.model_path),
        },
        "agent": {
            "provider": "gemini",
            "configured": bool(settings.gemini_api_key),
            "implementation_status": "Gemini tool-calling agent enabled",
        },
        "database": {
            "backend": "postgresql" if settings.database_url else "sqlite",
            "configured": True,
            "implementation_status": "video library and sessions enabled",
        },
    }
