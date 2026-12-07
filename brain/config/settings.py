from functools import lru_cache

from pydantic import Field, field_validator

from shared.settings import CommonSettings


class BrainSettings(CommonSettings):
    """BRAIN configuration (env vars BEEBO_BRAIN_*)."""

    host: str = Field(default="127.0.0.1", validation_alias="BEEBO_BRAIN_HOST")
    port: int = Field(default=8000, ge=1, le=65535, validation_alias="BEEBO_BRAIN_PORT")
    ollama_host: str = Field(default="127.0.0.1", validation_alias="BEEBO_BRAIN_OLLAMA_HOST")
    ollama_port: int = Field(
        default=11434, ge=1, le=65535, validation_alias="BEEBO_BRAIN_OLLAMA_PORT"
    )
    ollama_model: str = Field(
        default="gemma3:4b", min_length=1, validation_alias="BEEBO_BRAIN_OLLAMA_MODEL"
    )
    ollama_timeout_seconds: float = Field(
        default=120.0, gt=0, le=600, validation_alias="BEEBO_BRAIN_OLLAMA_TIMEOUT_SECONDS"
    )
    # One image (~256 tokens), the prompt and a 256-token reply fit easily; a smaller
    # context than Ollama's default keeps RAM use down on a 16 GB laptop.
    ollama_num_ctx: int = Field(
        default=2048, ge=512, le=32768, validation_alias="BEEBO_BRAIN_OLLAMA_NUM_CTX"
    )
    # JSONL record of every AI response. Empty string turns it off.
    ai_log_file: str = Field(
        default="logs/ai_responses.jsonl", validation_alias="BEEBO_BRAIN_AI_LOG_FILE"
    )
    max_image_bytes: int = Field(
        default=5_000_000, gt=0, validation_alias="BEEBO_BRAIN_MAX_IMAGE_BYTES"
    )

    @field_validator("ollama_model")
    @classmethod
    def strip_model_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("model name must not be blank")
        return cleaned

    @property
    def ollama_base_url(self) -> str:
        return f"http://{self.ollama_host}:{self.ollama_port}"


@lru_cache
def get_settings() -> BrainSettings:
    return BrainSettings()
