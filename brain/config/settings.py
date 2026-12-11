from functools import lru_cache

from pydantic import Field, field_validator

from shared.settings import CommonSettings


class BrainSettings(CommonSettings):
    """BRAIN configuration (env vars BEEBO_BRAIN_*)."""

    host: str = Field(default="127.0.0.1", validation_alias="BEEBO_BRAIN_HOST")
    port: int = Field(default=8000, ge=1, le=65535, validation_alias="BEEBO_BRAIN_PORT")
    gemini_api_key: str = Field(default="", validation_alias="BEEBO_BRAIN_GEMINI_API_KEY")
    gemini_model: str = Field(
        default="gemini-3.5-flash-lite", min_length=1, validation_alias="BEEBO_BRAIN_GEMINI_MODEL"
    )
    gemini_timeout_seconds: float = Field(
        default=30.0, gt=0, le=300, validation_alias="BEEBO_BRAIN_GEMINI_TIMEOUT_SECONDS"
    )
    # Separate flag to log full LLM requests & responses even when BEEBO_LOG_LEVEL=INFO.
    llm_debug: bool = Field(default=False, validation_alias="BEEBO_BRAIN_LLM_DEBUG")
    # Maximum agent loop steps in LangGraph per user turn.
    agent_max_steps: int = Field(
        default=4, ge=1, le=10, validation_alias="BEEBO_BRAIN_AGENT_MAX_STEPS"
    )
    # Folder of skill .md files the model may use (see skills/_TEMPLATE.md).
    skills_dir: str = Field(default="skills", validation_alias="BEEBO_BRAIN_SKILLS_DIR")
    # Persistent SQLite + NumPy lightweight vector memory database.
    memory_db_path: str = Field(
        default="data/beebo_memory.db", validation_alias="BEEBO_BRAIN_MEMORY_DB_PATH"
    )
    # JSONL record of every AI response. Empty string turns it off.
    ai_log_file: str = Field(
        default="logs/ai_responses.jsonl", validation_alias="BEEBO_BRAIN_AI_LOG_FILE"
    )
    max_image_bytes: int = Field(
        default=5_000_000, gt=0, validation_alias="BEEBO_BRAIN_MAX_IMAGE_BYTES"
    )

    @field_validator("gemini_model")
    @classmethod
    def strip_model_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("model name must not be blank")
        return cleaned


@lru_cache
def get_settings() -> BrainSettings:
    return BrainSettings()
