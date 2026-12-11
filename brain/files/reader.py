"""Session-only file upload & reading store.

Files uploaded by the user are held only in RAM for the current session so the AI can read,
analyze, and answer questions about them WITHOUT saving their contents to long-term memory.
"""

from __future__ import annotations

import io
import threading
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

DEFAULT_MAX_FILE_BYTES = 2_000_000  # 2 MB
_MAX_EXCERPT_CHARS = 3500
_TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".csv",
    ".json",
    ".py",
    ".log",
    ".yaml",
    ".yml",
    ".xml",
    ".html",
    ".htm",
    ".ini",
    ".cfg",
    ".env",
    ".js",
    ".ts",
    ".sh",
    ".bat",
}


@dataclass(frozen=True)
class SessionFile:
    file_id: str
    filename: str
    size_bytes: int
    content: str
    uploaded_at: str


def extract_text_from_bytes(filename: str, raw: bytes) -> str:
    """Decode supported text/code/CSV/JSON/PDF files into clean text."""

    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return _extract_pdf(raw)
    if ext and ext not in _TEXT_EXTENSIONS:
        # Try UTF-8 decode anyway for extensionless or custom plain-text files
        try:
            text = raw.decode("utf-8")
            if "\x00" in text:
                raise ValueError(f"Unsupported binary file type: {ext}")
            return text
        except UnicodeDecodeError as exc:
            raise ValueError(f"Unsupported file type: {ext}") from exc
    return raw.decode("utf-8", errors="replace")


def _extract_pdf(raw: bytes) -> str:
    try:
        from pypdf import PdfReader  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ValueError(
            "PDF reading requires pypdf (pip install pypdf). Plain text/md/csv/json work directly."
        ) from exc
    reader = PdfReader(io.BytesIO(raw))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(p.strip() for p in pages if p.strip())


class ActiveFileStore:
    """In-memory session store for user-uploaded files (cleared on restart)."""

    def __init__(self, max_file_bytes: int = DEFAULT_MAX_FILE_BYTES, max_files: int = 8) -> None:
        self._max_file_bytes = max_file_bytes
        self._max_files = max(1, max_files)
        self._lock = threading.Lock()
        self._files: list[SessionFile] = []

    def add_bytes(self, filename: str, raw: bytes) -> SessionFile:
        cleaned_name = Path(filename or "uploaded.txt").name
        if not raw:
            raise ValueError("Uploaded file is empty.")
        if len(raw) > self._max_file_bytes:
            raise ValueError(
                f"File '{cleaned_name}' exceeds {self._max_file_bytes // 1024} KB limit."
            )
        text = extract_text_from_bytes(cleaned_name, raw).strip()
        if not text:
            raise ValueError(f"No readable text found in '{cleaned_name}'.")

        item = SessionFile(
            file_id=uuid.uuid4().hex[:10],
            filename=cleaned_name,
            size_bytes=len(raw),
            content=text,
            uploaded_at=datetime.now(UTC).strftime("%H:%M:%S"),
        )
        with self._lock:
            # Replace same filename if re-uploaded
            self._files = [f for f in self._files if f.filename != cleaned_name]
            self._files.append(item)
            if len(self._files) > self._max_files:
                self._files = self._files[-self._max_files :]
        return item

    def list_files(self) -> list[SessionFile]:
        with self._lock:
            return list(self._files)

    def get(self, file_id: str) -> SessionFile | None:
        with self._lock:
            for item in self._files:
                if item.file_id == file_id:
                    return item
        return None

    def remove(self, file_id: str) -> bool:
        with self._lock:
            before = len(self._files)
            self._files = [f for f in self._files if f.file_id != file_id]
            return len(self._files) < before

    def clear(self) -> None:
        with self._lock:
            self._files.clear()

    def read_excerpt(
        self, filename: str = "", query: str = "", max_chars: int = _MAX_EXCERPT_CHARS
    ) -> str:
        """Return matching file contents for the current task (never persisted to memory)."""

        files = self.list_files()
        if not files:
            return (
                "No files are uploaded right now. "
                "Ask the user to upload a file in the dashboard."
            )

        target = None
        wanted = filename.strip().lower()
        if wanted:
            for f in files:
                if f.filename.lower() == wanted or wanted in f.filename.lower():
                    target = f
                    break
        if target is None:
            target = files[-1]  # most recently uploaded file

        content = target.content
        q = query.strip().lower()
        if q and len(content) > max_chars:
            lines = content.splitlines()
            hits = [
                f"L{idx + 1}: {line}"
                for idx, line in enumerate(lines)
                if any(word in line.lower() for word in q.split() if len(word) >= 2)
            ]
            if hits:
                joined = "\n".join(hits)[:max_chars]
                return f"File '{target.filename}' (matching lines):\n{joined}"

        clipped = content[:max_chars]
        suffix = "\n...[truncated]" if len(content) > max_chars else ""
        return f"File '{target.filename}' ({len(content)} chars):\n{clipped}{suffix}"

    def summary_for_prompt(self) -> str:
        files = self.list_files()
        if not files:
            return ""
        names = ", ".join(f"{f.filename} ({len(f.content)} chars)" for f in files)
        return (
            f"Session files available (temporary, do NOT save to long-term memory): {names}. "
            "Use the read_file skill to inspect them."
        )
