import asyncio
from collections import deque

class QueueManager:
    def __init__(self, max_concurrent: int = 2):
        self.semaphore = asyncio.Semaphore(max_concurrent)
        self._pending = 0
        self._running = 0
        self._lock = asyncio.Lock()

    async def acquire(self):
        async with self._lock:
            self._pending += 1
        await self.semaphore.acquire()
        async with self._lock:
            self._pending -= 1
            self._running += 1

    def release(self):
        self.semaphore.release()
        async def _update():
            async with self._lock:
                self._running -= 1
        # On ne peut pas await ici, on planifie la coroutine
        asyncio.create_task(_update())

    async def status(self):
        async with self._lock:
            return {"running": self._running, "pending": self._pending}