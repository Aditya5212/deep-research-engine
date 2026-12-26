"""Idempotent event deduplication backends (in-memory LRU+TTL and Postgres-backed)."""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from typing import Any

logger = logging.getLogger("deep_research_engine.idempotency")

DEFAULT_MAX_CACHE_ENTRIES = 10_000
DEFAULT_TTL_SECONDS = 86_400  # 24 hours


class EventDeduplicator(ABC):
    """Contract for atomic event_id deduplication across Kafka consumers."""

    @property
    @abstractmethod
    def backend(self) -> str:
        """Short name of the deduplication backend (e.g. 'memory', 'postgres')."""

    @property
    @abstractmethod
    def duplicates_skipped(self) -> int:
        """Count of duplicate claims rejected since startup."""

    @property
    @abstractmethod
    def claimed_count(self) -> int:
        """Count of unique event_ids accepted since startup."""

    @abstractmethod
    async def claim(self, event_id: str, thread_id: str, source: str = "") -> bool:
        """Atomically claim ``event_id``.

        Returns True if this is the first time the event is seen (safe to process),
        or False if it was already claimed (duplicate — skip processing).
        """

    async def close(self) -> None:
        """Release any backend resources if owned."""


class InMemoryEventDeduplicator(EventDeduplicator):
    """O(1) bounded LRU + TTL in-memory deduplicator (used as L1 cache and fallback)."""

    def __init__(
        self,
        max_entries: int = DEFAULT_MAX_CACHE_ENTRIES,
        ttl_seconds: float = DEFAULT_TTL_SECONDS,
    ) -> None:
        self.max_entries = max(1, max_entries)
        self.ttl_seconds = max(1.0, ttl_seconds)
        self._entries: OrderedDict[str, float] = OrderedDict()
        self._duplicates_skipped = 0
        self._claimed_count = 0

    @property
    def backend(self) -> str:
        return "memory"

    @property
    def duplicates_skipped(self) -> int:
        return self._duplicates_skipped

    @property
    def claimed_count(self) -> int:
        return self._claimed_count

    def _evict_expired(self, now: float) -> None:
        cutoff = now - self.ttl_seconds
        while self._entries:
            oldest_id, oldest_ts = next(iter(self._entries.items()))
            if oldest_ts >= cutoff:
                break
            self._entries.popitem(last=False)

    def contains(self, event_id: str) -> bool:
        """Check whether an unexpired ``event_id`` is currently cached."""
        if not event_id:
            return False
        ts = self._entries.get(event_id)
        if ts is None:
            return False
        if (time.monotonic() - ts) > self.ttl_seconds:
            self._entries.pop(event_id, None)
            return False
        self._entries.move_to_end(event_id)
        return True

    def mark(self, event_id: str) -> None:
        """Record ``event_id`` in the LRU cache without counting as a duplicate."""
        if not event_id:
            return
        now = time.monotonic()
        self._evict_expired(now)
        self._entries[event_id] = now
        self._entries.move_to_end(event_id)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)

    async def claim(self, event_id: str, thread_id: str, source: str = "") -> bool:
        if not event_id:
            return True
        now = time.monotonic()
        self._evict_expired(now)
        if event_id in self._entries:
            self._entries.move_to_end(event_id)
            self._duplicates_skipped += 1
            return False
        self._entries[event_id] = now
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
        self._claimed_count += 1
        return True


class PostgresEventDeduplicator(EventDeduplicator):
    """Durable, replica-safe deduplicator backed by Postgres + in-memory L1 cache.

    Uses ``INSERT ... ON CONFLICT (event_id) DO NOTHING RETURNING event_id`` so
    concurrent consumers and restarted instances cannot process the same event twice.
    Falls back to the L1 in-memory cache if Postgres is temporarily unreachable.
    """

    def __init__(
        self,
        pool: Any,
        *,
        max_cache_entries: int = DEFAULT_MAX_CACHE_ENTRIES,
        ttl_seconds: float = DEFAULT_TTL_SECONDS,
    ) -> None:
        self._pool = pool
        self._l1 = InMemoryEventDeduplicator(
            max_entries=max_cache_entries,
            ttl_seconds=ttl_seconds,
        )
        self._duplicates_skipped = 0
        self._claimed_count = 0
        self._fallback_hits = 0

    @property
    def backend(self) -> str:
        return "postgres"

    @property
    def duplicates_skipped(self) -> int:
        return self._duplicates_skipped

    @property
    def claimed_count(self) -> int:
        return self._claimed_count

    @property
    def fallback_hits(self) -> int:
        return self._fallback_hits

    async def setup(self) -> None:
        """Create the ``processed_events`` idempotency table if it does not exist."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS processed_events (
                        event_id TEXT PRIMARY KEY,
                        thread_id TEXT NOT NULL,
                        source TEXT NOT NULL DEFAULT '',
                        processed_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    )
                    """
                )
                await cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_processed_events_thread
                        ON processed_events (thread_id, processed_at DESC)
                    """
                )

    async def claim(self, event_id: str, thread_id: str, source: str = "") -> bool:
        if not event_id:
            return True
        if self._l1.contains(event_id):
            self._duplicates_skipped += 1
            return False
        try:
            async with self._pool.connection() as conn:
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        INSERT INTO processed_events (event_id, thread_id, source)
                        VALUES (%s, %s, %s)
                        ON CONFLICT (event_id) DO NOTHING
                        RETURNING event_id
                        """,
                        (event_id, thread_id, source),
                    )
                    row = await cur.fetchone()
        except Exception as exc:
            self._fallback_hits += 1
            logger.warning(
                "[IDEMPOTENCY] Postgres claim failed (%s: %s) — falling back to L1 cache",
                type(exc).__name__,
                exc,
            )
            claimed = await self._l1.claim(event_id, thread_id, source)
            if claimed:
                self._claimed_count += 1
            else:
                self._duplicates_skipped += 1
            return claimed

        self._l1.mark(event_id)
        if row is None:
            self._duplicates_skipped += 1
            return False
        self._claimed_count += 1
        return True

    async def prune_older_than_days(self, days: int = 7) -> int:
        """Delete processed_events older than ``days`` to bound table growth."""
        safe_days = max(1, int(days))
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    DELETE FROM processed_events
                    WHERE processed_at < NOW() - make_interval(days => %s)
                    """,
                    (safe_days,),
                )
                return max(0, int(cur.rowcount or 0))
