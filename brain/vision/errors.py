"""Errors raised while checking an image or calling the local vision model."""


class VisionError(Exception):
    """Base for vision failures that the API turns into a JSON response."""

    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


class ImageRejectedError(VisionError):
    """The upload is missing, too large, or not a JPEG or PNG."""

    def __init__(self, message: str, status_code: int) -> None:
        self.status_code = status_code
        super().__init__(message)


class OllamaUnavailableError(VisionError):
    """Ollama could not be reached, or the configured model is not available."""


class OllamaTimeoutError(VisionError):
    """Ollama did not finish within the configured timeout."""


class ModelOutputError(VisionError):
    """Ollama responded, but the body was not a valid observation."""
