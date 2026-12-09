from functools import lru_cache

from pydantic import Field

from shared.settings import CommonSettings


class BodySettings(CommonSettings):
    """BODY configuration (env vars BEEBO_BODY_*)."""

    brain_host: str = Field(default="127.0.0.1", validation_alias="BEEBO_BODY_BRAIN_HOST")
    brain_port: int = Field(default=8000, ge=1, le=65535, validation_alias="BEEBO_BODY_BRAIN_PORT")
    # Longer than BRAIN's Gemini timeout so BRAIN can report its own timeout first.
    request_timeout_seconds: float = Field(
        default=150.0, gt=0, le=900, validation_alias="BEEBO_BODY_REQUEST_TIMEOUT_SECONDS"
    )

    camera_enabled: bool = Field(default=True, validation_alias="BEEBO_BODY_CAMERA_ENABLED")
    camera_index: int = Field(default=0, ge=0, validation_alias="BEEBO_BODY_CAMERA_INDEX")
    camera_width: int = Field(
        default=640, ge=64, le=4096, validation_alias="BEEBO_BODY_CAMERA_WIDTH"
    )
    camera_height: int = Field(
        default=480, ge=48, le=4096, validation_alias="BEEBO_BODY_CAMERA_HEIGHT"
    )
    upload_max_width: int = Field(
        default=512, ge=64, le=4096, validation_alias="BEEBO_BODY_UPLOAD_MAX_WIDTH"
    )
    jpeg_quality: int = Field(default=70, ge=10, le=100, validation_alias="BEEBO_BODY_JPEG_QUALITY")

    # Off by default: photos are sent only when BRAIN asks for one during a conversation.
    periodic_look_enabled: bool = Field(
        default=False, validation_alias="BEEBO_BODY_PERIODIC_LOOK_ENABLED"
    )
    look_interval_seconds: float = Field(
        default=3.0, ge=0.2, le=600, validation_alias="BEEBO_BODY_LOOK_INTERVAL_SECONDS"
    )
    health_interval_seconds: float = Field(
        default=10.0, ge=1, le=600, validation_alias="BEEBO_BODY_HEALTH_INTERVAL_SECONDS"
    )
    max_idle_look_seconds: float = Field(
        default=30.0, ge=1, le=3600, validation_alias="BEEBO_BODY_MAX_IDLE_LOOK_SECONDS"
    )
    change_threshold: float = Field(
        default=8.0, ge=0, le=255, validation_alias="BEEBO_BODY_CHANGE_THRESHOLD"
    )

    speech_enabled: bool = Field(default=True, validation_alias="BEEBO_BODY_SPEECH_ENABLED")
    # Unified TTS provider: "google_cloud" (Chirp 3: HD for Hindi+English) or "os".
    tts_provider: str = Field(default="google_cloud", validation_alias="BEEBO_BODY_TTS_PROVIDER")
    google_credentials: str = Field(
        default="", validation_alias="GOOGLE_APPLICATION_CREDENTIALS"
    )
    tts_voice_hi: str = Field(
        default="hi-IN-Chirp3-HD-Aoede", validation_alias="BEEBO_BODY_TTS_VOICE_HI"
    )
    tts_voice_en: str = Field(
        default="en-IN-Chirp3-HD-Aoede", validation_alias="BEEBO_BODY_TTS_VOICE_EN"
    )
    tts_speaking_rate: float = Field(
        default=0.95, ge=0.25, le=2.0, validation_alias="BEEBO_BODY_TTS_SPEAKING_RATE"
    )
    # -10 (slow) to 10 (fast) — used only for OS fallback voice
    speech_rate: int = Field(default=0, ge=-10, le=10, validation_alias="BEEBO_BODY_SPEECH_RATE")
    speech_min_interval_seconds: float = Field(
        default=10.0, ge=0, le=3600, validation_alias="BEEBO_BODY_SPEECH_MIN_INTERVAL_SECONDS"
    )
    listen_enabled: bool = Field(default=True, validation_alias="BEEBO_BODY_LISTEN_ENABLED")
    wake_word: str = Field(default="beebo", min_length=1, validation_alias="BEEBO_BODY_WAKE_WORD")
    listen_language: str = Field(
        default="hi-en", min_length=2, validation_alias="BEEBO_BODY_LISTEN_LANGUAGE"
    )
    # Empty = system default microphone. A number (0, 1, ...) or a device name also works.
    mic_device: str = Field(default="", validation_alias="BEEBO_BODY_MIC_DEVICE")

    # Safe Raspberry Pi / device command execution (strictly restricted; no destructive commands).
    commands_enabled: bool = Field(default=True, validation_alias="BEEBO_BODY_COMMANDS_ENABLED")
    commands_safe_mode: bool = Field(
        default=True, validation_alias="BEEBO_BODY_COMMANDS_SAFE_MODE"
    )
    command_timeout_seconds: float = Field(
        default=10.0, gt=0, le=60, validation_alias="BEEBO_BODY_COMMAND_TIMEOUT_SECONDS"
    )

    display_enabled: bool = Field(default=True, validation_alias="BEEBO_BODY_DISPLAY_ENABLED")
    fullscreen: bool = Field(default=False, validation_alias="BEEBO_BODY_FULLSCREEN")
    window_width: int = Field(
        default=1280, ge=160, le=7680, validation_alias="BEEBO_BODY_WINDOW_WIDTH"
    )
    window_height: int = Field(
        default=720, ge=120, le=4320, validation_alias="BEEBO_BODY_WINDOW_HEIGHT"
    )
    fps: int = Field(default=30, ge=5, le=120, validation_alias="BEEBO_BODY_FPS")

    @property
    def brain_url(self) -> str:
        return f"http://{self.brain_host}:{self.brain_port}"


@lru_cache
def get_settings() -> BodySettings:
    return BodySettings()
