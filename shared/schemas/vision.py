"""Vision analysis contract: what BRAIN saw and how BEEBO reacts to it."""

from typing import Self

from pydantic import BaseModel, Field, field_validator, model_validator

from shared.schemas.reaction import Reaction

_MAX_DESCRIPTION = 500
_MAX_SCENE = 80
_MAX_OBJECTS = 20
_MAX_OBJECT_NAME = 40


class Observation(BaseModel):
    """What the vision model reports about one image. Values come from the model."""

    description: str = Field(min_length=1, max_length=_MAX_DESCRIPTION)
    objects: list[str] = Field(default_factory=list, max_length=_MAX_OBJECTS)
    scene: str = Field(min_length=1, max_length=_MAX_SCENE)

    @field_validator("description", "scene")
    @classmethod
    def strip_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must not be blank")
        return cleaned

    @field_validator("objects")
    @classmethod
    def clean_objects(cls, value: list[str]) -> list[str]:
        cleaned = [item.strip() for item in value]
        if any(not item for item in cleaned):
            raise ValueError("object names must not be blank")
        if any(len(item) > _MAX_OBJECT_NAME for item in cleaned):
            raise ValueError(f"object names must be at most {_MAX_OBJECT_NAME} characters")
        return cleaned


class VisionAnalyzeResponse(BaseModel):
    """Body of POST /api/v1/vision/analyze, for both success and failure."""

    success: bool
    observation: Observation | None = None
    reaction: Reaction | None = None
    processing_time_ms: int = Field(ge=0)
    error: str | None = None

    @model_validator(mode="after")
    def success_matches_payload(self) -> Self:
        if self.success and (self.observation is None or self.reaction is None):
            raise ValueError("successful analysis requires an observation and a reaction")
        if self.success and self.error:
            raise ValueError("successful analysis cannot include an error")
        if not self.success and (self.observation is not None or self.reaction is not None):
            raise ValueError("failed analysis cannot include an observation or a reaction")
        if not self.success and not (self.error and self.error.strip()):
            raise ValueError("failed analysis requires an error")
        return self
