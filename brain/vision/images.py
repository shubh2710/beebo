"""Checks that an upload is a JPEG or PNG within the configured size."""

from typing import Protocol

from brain.vision.errors import ImageRejectedError

_JPEG_PREFIX = b"\xff\xd8\xff"
_PNG_PREFIX = b"\x89PNG\r\n\x1a\n"
_READ_CHUNK = 64 * 1024


class AsyncByteReader(Protocol):
    """Enough of UploadFile to read an image without importing FastAPI."""

    async def read(self, size: int = -1) -> bytes: ...


async def read_image(source: AsyncByteReader, max_bytes: int) -> bytes:
    """Read up to max_bytes and require JPEG or PNG magic bytes."""

    chunks: list[bytes] = []
    total = 0
    while True:
        block = await source.read(_READ_CHUNK)
        if not block:
            break
        total += len(block)
        if total > max_bytes:
            raise ImageRejectedError("Image exceeds the configured maximum size.", 413)
        chunks.append(block)

    data = b"".join(chunks)
    if not data:
        raise ImageRejectedError("Image is empty.", 400)
    if not (data.startswith(_JPEG_PREFIX) or data.startswith(_PNG_PREFIX)):
        raise ImageRejectedError("Image must be JPEG or PNG.", 400)
    return data
