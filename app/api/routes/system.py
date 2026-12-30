from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.session import get_db

router = APIRouter()


@router.get("/system")
def system_info() -> dict[str, object]:
    backend = settings.detector_backend.strip().lower()
    remote = backend == "sagemaker"
    hosted = backend in {"roboflow", "roboflow_hosted"}
    return {
        "runtime": "remote_gpu" if remote else ("hosted_inference" if hosted else "cpu"),
        "replay_sample_interval_seconds": settings.frame_sample_interval_seconds,
        "media_root": settings.media_root,
        "detector": {
            "backend": settings.detector_backend,
            "model_configured": (
                bool(settings.aws_region and settings.sagemaker_endpoint_name)
                if remote else (bool(settings.roboflow_model_id) if hosted else bool(settings.model_path))
            ),
            "model_id": settings.roboflow_model_id if hosted else None,
            "endpoint_name": settings.sagemaker_endpoint_name if remote else None,
            "region": settings.aws_region if remote else None,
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



@router.get("/system/readiness")
def system_readiness(db: Session = Depends(get_db)) -> dict[str, object]:
    """Verify that the API process can execute a simple database query."""
    try:
        db.execute(text("SELECT 1"))
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="API process is running, but the database is not reachable.",
        ) from exc

    return {
        "status": "ready",
        "database_backend": db.get_bind().dialect.name,
        "agent_configured": bool(settings.gemini_api_key),
    }
