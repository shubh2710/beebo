"""Thread-safe shared state between the background threads and the eye loop."""

from __future__ import annotations

import threading

from shared.schemas.reaction import Expression, Reaction


class ReactionBoard:
    """Workers write, the eye loop reads. Reads never wait on network or camera."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._reaction: Reaction | None = None
        self._online = False
        self._listening = False

    def publish(self, reaction: Reaction) -> None:
        with self._lock:
            self._reaction = reaction
            self._online = True

    def set_online(self, online: bool) -> None:
        with self._lock:
            self._online = online

    @property
    def online(self) -> bool:
        with self._lock:
            return self._online

    def set_listening(self, listening: bool) -> None:
        with self._lock:
            self._listening = listening

    @property
    def listening(self) -> bool:
        with self._lock:
            return self._listening

    def expression(self) -> Expression:
        """What the eyes should show now. Without BRAIN, BEEBO looks sleepy."""

        with self._lock:
            if not self._online:
                return Expression.SLEEPY
            if self._reaction is None:
                return Expression.NEUTRAL
            return self._reaction.expression
