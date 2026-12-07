"""Allows one vision call at a time so a 4B model cannot stack on 16 GB of RAM."""

import asyncio


class InferenceGate:
    """Rejects a new request immediately when one analysis is already running."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()

    async def try_acquire(self) -> bool:
        """Return False when busy. The check and acquire do not yield while the lock is free."""

        if self._lock.locked():
            return False
        await self._lock.acquire()
        return True

    def release(self) -> None:
        self._lock.release()
