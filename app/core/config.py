from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Drone Security Analyst Agent"
    app_env: str = "development"
    log_level: str = "INFO"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    detector_backend: str = "roboflow"
    roboflow_api_key: str | None = None
    roboflow_api_url: str = "https://serverless.roboflow.com"
    roboflow_model_id: str = "rfdetr-nano"

    model_path: str | None = None
    model_input_size: int = 640
    model_confidence: float = 0.25
    model_nms_iou: float = 0.45
    aws_region: str | None = None
    sagemaker_endpoint_name: str | None = None

    frame_sample_interval_seconds: int = 1
    max_video_file_mb: int = 1000
    media_root: str = "./data/media"

    gemini_api_key: str | None = None
    gemini_model: str = "gemini-3.8-flash"
    database_url: str | None = None

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
