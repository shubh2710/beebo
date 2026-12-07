from functools import lru_cache

from pydantic import Field

from shared.settings import CommonSettings


class BodySettings(CommonSettings):
    """BODY configuration (env vars BEEBO_BODY_*)."""

    brain_host: str = Field(default="127.0.0.1", validation_alias="BEEBO_BODY_BRAIN_HOST")
    brain_port: int = Field(default=8000, ge=1, le=65535, validation_alias="BEEBO_BODY_BRAIN_PORT")

    @property
    def brain_url(self) -> str:
        return f"http://{self.brain_host}:{self.brain_port}"


@lru_cache
def get_settings() -> BodySettings:
    return BodySettings()
