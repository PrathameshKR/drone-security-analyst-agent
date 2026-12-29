from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, ConfigDict, field_validator, model_validator

from app.schemas.security_event import NormalizedPoint


class VideoRestrictedZoneCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    polygon: list[NormalizedPoint] = Field(min_length=3, max_length=100)
    monitored_class_ids: list[int] = Field(
        default_factory=lambda: [0, 1, 2, 3, 5, 7],
        min_length=1,
        max_length=80,
    )
    severity: Literal["low", "medium", "high"] = "high"
    enabled: bool = True

    @field_validator("monitored_class_ids")
    @classmethod
    def validate_class_ids(cls, values):
        if len(values) != len(set(values)):
            raise ValueError("monitored_class_ids must not contain duplicates")
        if any(class_id < 0 or class_id > 79 for class_id in values):
            raise ValueError("monitored_class_ids must be COCO class IDs 0 through 79")
        return values

    @model_validator(mode="after")
    def validate_polygon_area(self):
        points = self.polygon
        area_twice = 0.0
        for index, point in enumerate(points):
            following = points[(index + 1) % len(points)]
            area_twice += point.x * following.y - following.x * point.y
        if abs(area_twice) < 1e-8:
            raise ValueError("polygon must have a non-zero area")
        return self


class VideoRestrictedZoneRead(BaseModel):
    id: str
    video_id: str
    name: str
    polygon: list[NormalizedPoint]
    monitored_class_ids: list[int]
    severity: str
    enabled: bool
    created_at: datetime
