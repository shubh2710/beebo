"""Compact conversation memory: keeps last 10 chats, then summarizes older ones + image notes."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from shared.schemas.chat import ChatTurn

MAX_CHATS = 10
MAX_SUMMARY_CHARS = 350
_MAX_NOTE_CHARS = 120


@dataclass(frozen=True)
class ChatExchange:
    user: str
    beebo: str
    image_note: str | None = None


Summarizer = Callable[[str, list[ChatExchange]], Awaitable[str]]


class ConversationMemory:
    """Stores the last `max_chats` exchanges and a compact rolling summary of older ones."""

    def __init__(self, max_chats: int = MAX_CHATS) -> None:
        self._max_chats = max(1, max_chats)
        self._exchanges: list[ChatExchange] = []
        self._summary: str = ""
        self._last_image_note: str = ""

    @property
    def summary(self) -> str:
        return self._summary

    @property
    def exchange_count(self) -> int:
        return len(self._exchanges)

    def recent_turns(self) -> list[ChatTurn]:
        turns: list[ChatTurn] = []
        for ex in self._exchanges:
            turns.append(ChatTurn(role="user", text=ex.user[:240], image_note=ex.image_note))
            turns.append(ChatTurn(role="beebo", text=ex.beebo[:240]))
        return turns

    def record_vision_note(self, description: str) -> None:
        cleaned = _clip(description, _MAX_NOTE_CHARS)
        if cleaned:
            self._last_image_note = cleaned

    def record_exchange(
        self, user_text: str, beebo_reply: str, image_note: str | None = None
    ) -> None:
        note = _clip(image_note or self._last_image_note, _MAX_NOTE_CHARS) or None
        self._exchanges.append(
            ChatExchange(
                user=_clip(user_text, 240),
                beebo=_clip(beebo_reply, 240),
                image_note=note,
            )
        )
        if image_note:
            self._last_image_note = _clip(image_note, _MAX_NOTE_CHARS)

    async def compact_if_needed(self, summarizer: Summarizer | None = None) -> bool:
        """If more than max_chats are stored, summarize the oldest ones into `summary`."""

        if len(self._exchanges) <= self._max_chats:
            return False
        overflow = len(self._exchanges) - self._max_chats
        dropped = self._exchanges[:overflow]
        self._exchanges = self._exchanges[overflow:]

        if summarizer is not None:
            try:
                new_summary = await summarizer(self._summary, dropped)
                cleaned = _clip(new_summary, MAX_SUMMARY_CHARS)
                if cleaned:
                    self._summary = cleaned
                    return True
            except Exception:
                pass

        self._summary = _local_summary(self._summary, dropped)
        return True

    def format_for_prompt(self) -> str:
        """Compact text block for the LLM prompt (minimizes token usage)."""

        parts: list[str] = []
        if self._summary:
            parts.append(f"Memory: {self._summary}")
        if self._exchanges:
            lines = []
            for ex in self._exchanges:
                seen = f" [saw: {ex.image_note}]" if ex.image_note else ""
                lines.append(f"U: {ex.user}{seen}\nB: {ex.beebo}")
            parts.append("Recent:\n" + "\n".join(lines))
        elif self._last_image_note:
            parts.append(f"Last seen: {self._last_image_note}")
        return "\n".join(parts)


def _local_summary(existing: str, dropped: list[ChatExchange]) -> str:
    bits: list[str] = [existing] if existing else []
    for ex in dropped:
        piece = f"U:{_clip(ex.user, 45)}->B:{_clip(ex.beebo, 45)}"
        if ex.image_note:
            piece += f" ({_clip(ex.image_note, 45)})"
        bits.append(piece)
    combined = "; ".join(bits)
    if len(combined) > MAX_SUMMARY_CHARS:
        combined = combined[-MAX_SUMMARY_CHARS:].lstrip("; ")
    return combined


def _clip(text: str, limit: int) -> str:
    return " ".join(text.split())[:limit].strip()
