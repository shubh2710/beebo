"""Lightweight persistent SQLite + NumPy vector memory for BEEBO.

Stores only important facts (names, locations, maps, notes, schedules, preferences, tasks)
plus a compact conversation summary persisted across restarts. Uses a fast 256-dim hashed
word + character n-gram embedding so semantic search works offline with zero extra packages
on both Windows and Raspberry Pi.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

EMBEDDING_DIM = 256
_DEDUP_THRESHOLD = 0.92
_TOKEN_RE = re.compile(r"[\w\u0900-\u097F]+", re.UNICODE)

MEMORY_CATEGORIES = (
    "name",
    "location",
    "map",
    "note",
    "schedule",
    "preference",
    "task",
    "general",
)


@dataclass(frozen=True)
class MemoryItem:
    id: int
    text: str
    category: str
    created_at: str
    updated_at: str


def embed_text(text: str) -> np.ndarray:
    """Compute a normalized 256-dim float32 vector using word + char n-gram feature hashing."""

    vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return vec

    for token in tokens:
        _add_feature(vec, f"w:{token}", weight=2.0)
        if len(token) >= 3:
            for i in range(len(token) - 2):
                _add_feature(vec, f"c3:{token[i : i + 3]}", weight=0.6)

    for i in range(len(tokens) - 1):
        _add_feature(vec, f"b:{tokens[i]}_{tokens[i + 1]}", weight=1.5)

    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return vec


def _add_feature(vec: np.ndarray, feature: str, weight: float) -> None:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little")
    idx = val % EMBEDDING_DIM
    sign = 1.0 if ((val >> 8) & 1) == 0 else -1.0
    vec[idx] += sign * weight


def _normalize_category(category: str) -> str:
    cleaned = (category or "general").strip().lower()
    if cleaned in MEMORY_CATEGORIES:
        return cleaned
    return "general"


def _now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")


class LightweightVectorMemory:
    """Thread-safe SQLite-backed lightweight vector store + persisted session summary."""

    def __init__(self, db_path: str | Path = "data/beebo_memory.db") -> None:
        self._db_path = Path(db_path)
        self._lock = threading.Lock()
        if str(self._db_path) != ":memory:":
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    text TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'general',
                    embedding BLOB NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS session_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            self._conn.commit()

    def add(self, text: str, category: str = "general") -> tuple[MemoryItem, bool]:
        """Store an important fact. Deduplicates near-identical memories."""

        cleaned = " ".join(text.split()).strip()[:300]
        if not cleaned:
            raise ValueError("Memory text must not be empty.")
        cat = _normalize_category(category)
        emb = embed_text(cleaned)
        now = _now_iso()

        with self._lock:
            rows = self._conn.execute(
                "SELECT id, text, category, embedding, created_at, updated_at FROM memories"
            ).fetchall()
            for row in rows:
                existing_emb = np.frombuffer(row["embedding"], dtype=np.float32)
                if existing_emb.size == EMBEDDING_DIM:
                    sim = float(np.dot(emb, existing_emb))
                    if sim >= _DEDUP_THRESHOLD:
                        self._conn.execute(
                            "UPDATE memories SET text=?, category=?, embedding=?, updated_at=? "
                            "WHERE id=?",
                            (cleaned, cat, emb.tobytes(), now, row["id"]),
                        )
                        self._conn.commit()
                        return (
                            MemoryItem(
                                id=int(row["id"]),
                                text=cleaned,
                                category=cat,
                                created_at=str(row["created_at"]),
                                updated_at=now,
                            ),
                            False,
                        )

            cur = self._conn.execute(
                "INSERT INTO memories (text, category, embedding, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (cleaned, cat, emb.tobytes(), now, now),
            )
            self._conn.commit()
            item = MemoryItem(
                id=int(cur.lastrowid or 0),
                text=cleaned,
                category=cat,
                created_at=now,
                updated_at=now,
            )
            return item, True

    def search(
        self, query: str, top_k: int = 4, min_score: float = 0.16
    ) -> list[tuple[MemoryItem, float]]:
        """Retrieve top-K semantically relevant memories using cosine similarity."""

        q_vec = embed_text(query)
        if float(np.linalg.norm(q_vec)) <= 1e-8:
            return []

        with self._lock:
            rows = self._conn.execute(
                "SELECT id, text, category, embedding, created_at, updated_at FROM memories"
            ).fetchall()

        scored: list[tuple[MemoryItem, float]] = []
        for row in rows:
            emb = np.frombuffer(row["embedding"], dtype=np.float32)
            if emb.size != EMBEDDING_DIM:
                continue
            score = float(np.dot(q_vec, emb))
            if score >= min_score:
                scored.append(
                    (
                        MemoryItem(
                            id=int(row["id"]),
                            text=str(row["text"]),
                            category=str(row["category"]),
                            created_at=str(row["created_at"]),
                            updated_at=str(row["updated_at"]),
                        ),
                        score,
                    )
                )
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[: max(1, top_k)]

    def list_all(self, limit: int = 100) -> list[MemoryItem]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, text, category, created_at, updated_at "
                "FROM memories ORDER BY id DESC LIMIT ?",
                (max(1, limit),),
            ).fetchall()
        return [
            MemoryItem(
                id=int(r["id"]),
                text=str(r["text"]),
                category=str(r["category"]),
                created_at=str(r["created_at"]),
                updated_at=str(r["updated_at"]),
            )
            for r in rows
        ]

    def delete(self, memory_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def clear(self) -> int:
        with self._lock:
            cur = self._conn.execute("DELETE FROM memories")
            self._conn.commit()
            return cur.rowcount

    def count(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS n FROM memories").fetchone()
            return int(row["n"]) if row else 0

    def get_session_value(self, key: str) -> str:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM session_state WHERE key = ?", (key,)
            ).fetchone()
            return str(row["value"]) if row else ""

    def set_session_value(self, key: str, value: str) -> None:
        now = _now_iso()
        with self._lock:
            self._conn.execute(
                "INSERT INTO session_state (key, value, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value, "
                "updated_at = excluded.updated_at",
                (key, value, now),
            )
            self._conn.commit()

    def get_session_summary(self) -> str:
        return self.get_session_value("conversation_summary")

    def set_session_summary(self, summary: str) -> None:
        self.set_session_value("conversation_summary", summary)

    def get_last_image_note(self) -> str:
        return self.get_session_value("last_image_note")

    def set_last_image_note(self, note: str) -> None:
        self.set_session_value("last_image_note", note)

    def close(self) -> None:
        with self._lock:
            self._conn.close()
