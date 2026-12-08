"""Errors raised while checking an image or calling the vision model."""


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


class ProviderUnavailableError(VisionError):
    """The vision provider could not be reached, or API credentials/model are invalid."""


class ProviderTimeoutError(VisionError):
    """The vision provider did not finish within the configured timeout."""


class ModelOutputError(VisionError):
    """The vision provider responded, but the body was not a valid observation."""
