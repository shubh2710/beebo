"""Chat contract for POST /api/v1/chat (voice/text + optional camera frame)."""

from typing import Any, Literal, Self

from pydantic import BaseModel, Field, model_validator

from shared.schemas.reaction import Reaction
from shared.schemas.vision import Observation


class ChatTurn(BaseModel):
    """One compact turn stored in BEEBO's short-term conversation memory."""

    role: Literal["user", "beebo"]
    text: str = Field(min_length=1, max_length=240)
    image_note: str | None = Field(default=None, max_length=160)


class ChatResponse(BaseModel):
    """Body of POST /api/v1/chat, for both success and failure.

    `requested_action` means BRAIN needs BODY to do something (for example
    "capture_image" or "run_command") and send the result back.
    """

    success: bool
    reply: str | None = None
    requested_action: str | None = Field(default=None, max_length=40)
    action_args: dict[str, Any] = Field(default_factory=dict)
    observation: Observation | None = None
    reaction: Reaction | None = None
    memory_saved: str | None = Field(default=None, max_length=240)
    processing_time_ms: int = Field(ge=0)
    error: str | None = None

    @model_validator(mode="after")
    def success_matches_payload(self) -> Self:
        if self.success and not (self.reply and self.reply.strip()) and not self.requested_action:
            raise ValueError("successful chat requires a reply or a requested action")
        if self.success and self.error:
            raise ValueError("successful chat cannot include an error")
        if not self.success and (self.reply is not None or self.requested_action):
            raise ValueError("failed chat cannot include a reply or a requested action")
        if not self.success and not (self.error and self.error.strip()):
            raise ValueError("failed chat requires an error")
        return self
