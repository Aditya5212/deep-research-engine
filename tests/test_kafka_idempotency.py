"""Unit tests for idempotent Kafka event consumers and deduplication backends."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.core.events import EventType, ResearchEvent, ResearchEventBus  # noqa: E402
from src.core.idempotency import (  # noqa: E402
    InMemoryEventDeduplicator,
    PostgresEventDeduplicator,
)


class _FakeProducer:
    def __init__(self) -> None:
        self.sent: list[tuple[str, bytes, bytes | None]] = []

    async def send_and_wait(self, topic: str, value: bytes, key: bytes | None = None) -> None:
        self.sent.append((topic, value, key))


class _FakeCursor:
    def __init__(self, store: set[str], *, fail: bool = False) -> None:
        self._store = store
        self._fail = fail
        self._last_row: tuple[str] | None = None
        self.rowcount = 0

    async def __aenter__(self) -> _FakeCursor:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def execute(self, query: str, params: tuple[object, ...] | None = None) -> None:
        if self._fail:
            raise RuntimeError("postgres down")
        q = query.strip().upper()
        if q.startswith("INSERT INTO PROCESSED_EVENTS") and params is not None:
            event_id = str(params[0])
            if event_id in self._store:
                self._last_row = None
            else:
                self._store.add(event_id)
                self._last_row = (event_id,)
        elif q.startswith("DELETE FROM PROCESSED_EVENTS"):
            self.rowcount = len(self._store)
            self._store.clear()

    async def fetchone(self) -> tuple[str] | None:
        return self._last_row


class _FakeConn:
    def __init__(self, store: set[str], *, fail: bool = False) -> None:
        self._store = store
        self._fail = fail

    async def __aenter__(self) -> _FakeConn:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self._store, fail=self._fail)


class _FakePool:
    def __init__(self, store: set[str] | None = None, *, fail: bool = False) -> None:
        self.store: set[str] = store if store is not None else set()
        self.fail = fail
        self.connection_calls = 0

    def connection(self) -> _FakeConn:
        self.connection_calls += 1
        return _FakeConn(self.store, fail=self.fail)


class TestInMemoryDeduplicator(unittest.IsolatedAsyncioTestCase):
    async def test_claim_deduplicates_and_tracks_counts(self) -> None:
        dedup = InMemoryEventDeduplicator(max_entries=3, ttl_seconds=60.0)
        self.assertTrue(await dedup.claim("e1", "t1", "orchestrator"))
        self.assertFalse(await dedup.claim("e1", "t1", "orchestrator"))
        self.assertTrue(await dedup.claim("e2", "t1", "subagent:tech"))
        self.assertEqual(dedup.claimed_count, 2)
        self.assertEqual(dedup.duplicates_skipped, 1)

    async def test_lru_eviction(self) -> None:
        dedup = InMemoryEventDeduplicator(max_entries=2, ttl_seconds=60.0)
        self.assertTrue(await dedup.claim("e1", "t1"))
        self.assertTrue(await dedup.claim("e2", "t1"))
        self.assertTrue(await dedup.claim("e3", "t1"))  # evicts e1
        self.assertTrue(await dedup.claim("e1", "t1"))  # accepted again after eviction
        self.assertFalse(await dedup.claim("e3", "t1"))


class TestPostgresDeduplicator(unittest.IsolatedAsyncioTestCase):
    async def test_atomic_claim_and_l1_cache_prevents_extra_db_hits(self) -> None:
        pool = _FakePool()
        dedup = PostgresEventDeduplicator(pool)
        await dedup.setup()
        calls_after_setup = pool.connection_calls

        self.assertTrue(await dedup.claim("ev-1", "t1", "subagent:tech"))
        self.assertEqual(pool.connection_calls, calls_after_setup + 1)

        # Second claim hits L1 cache directly — zero extra DB query
        self.assertFalse(await dedup.claim("ev-1", "t1", "subagent:tech"))
        self.assertEqual(pool.connection_calls, calls_after_setup + 1)
        self.assertEqual(dedup.duplicates_skipped, 1)

    async def test_restart_replica_shares_postgres_table(self) -> None:
        shared_store: set[str] = set()
        dedup1 = PostgresEventDeduplicator(_FakePool(shared_store))
        dedup2 = PostgresEventDeduplicator(_FakePool(shared_store))  # cold L1 cache

        self.assertTrue(await dedup1.claim("ev-restart", "t1", "orchestrator"))
        self.assertFalse(await dedup2.claim("ev-restart", "t1", "orchestrator"))
        self.assertEqual(dedup2.duplicates_skipped, 1)

    async def test_postgres_failure_falls_back_to_l1(self) -> None:
        dedup = PostgresEventDeduplicator(_FakePool(fail=True))
        self.assertTrue(await dedup.claim("ev-fb", "t1", "orchestrator"))
        self.assertFalse(await dedup.claim("ev-fb", "t1", "orchestrator"))
        self.assertEqual(dedup.fallback_hits, 1)
        self.assertEqual(dedup.duplicates_skipped, 1)


class TestEventBusIdempotency(unittest.IsolatedAsyncioTestCase):
    async def test_duplicate_kafka_message_skipped_and_counted(self) -> None:
        bus = ResearchEventBus(topic="research.events", dlq_topic="research.events.dlq")
        ev = ResearchEvent(
            event_id="dup-123",
            thread_id="s-dup",
            event_type=EventType.TOOL_STARTED,
            message="Running search",
        )
        msg = SimpleNamespace(
            topic="research.events",
            partition=0,
            offset=1,
            key=b"s-dup",
            value=ev.to_kafka_bytes(),
        )
        self.assertTrue(await bus._handle_raw_message(msg))
        self.assertTrue(await bus._handle_raw_message(msg))  # redelivery

        recent = bus.get_recent("s-dup")
        self.assertEqual(len(recent), 1)
        stats = bus.idempotency_stats()
        self.assertEqual(stats["events_processed"], 1)
        self.assertEqual(stats["duplicates_skipped"], 1)
        self.assertEqual(stats["loopback_skipped"], 0)

    async def test_self_published_loopback_not_counted_as_duplicate(self) -> None:
        bus = ResearchEventBus(topic="research.events", dlq_topic="research.events.dlq")
        bus._producer = _FakeProducer()  # type: ignore[assignment]
        ev = ResearchEvent(
            event_id="loop-1",
            thread_id="s-loop",
            event_type=EventType.PLANNING,
            message="Planning",
        )
        await bus.publish(ev)
        msg = SimpleNamespace(
            topic="research.events",
            partition=0,
            offset=2,
            key=b"s-loop",
            value=ev.to_kafka_bytes(),
        )
        self.assertTrue(await bus._handle_raw_message(msg))
        self.assertEqual(len(bus.get_recent("s-loop")), 1)
        stats = bus.idempotency_stats()
        self.assertEqual(stats["events_processed"], 1)
        self.assertEqual(stats["loopback_skipped"], 1)
        self.assertEqual(stats["duplicates_skipped"], 0)

    async def test_simulated_restart_skips_replayed_events_with_postgres(self) -> None:
        shared_store: set[str] = set()
        bus1 = ResearchEventBus(
            deduplicator=PostgresEventDeduplicator(_FakePool(shared_store)),
        )
        bus1._producer = _FakeProducer()  # type: ignore[assignment]
        ev = ResearchEvent(
            event_id="persist-1",
            thread_id="s-restart",
            event_type=EventType.RUN_STARTED,
            message="Started",
        )
        await bus1.publish(ev)

        # New orchestrator instance with cold memory & same durable store
        bus2 = ResearchEventBus(
            deduplicator=PostgresEventDeduplicator(_FakePool(shared_store)),
        )
        msg = SimpleNamespace(
            topic="research.events",
            partition=0,
            offset=5,
            key=b"s-restart",
            value=ev.to_kafka_bytes(),
        )
        await bus2._handle_raw_message(msg)
        self.assertEqual(bus2.get_recent("s-restart"), [])
        self.assertEqual(bus2.idempotency_stats()["duplicates_skipped"], 1)
        self.assertEqual(bus2.idempotency_stats()["backend"], "postgres")


if __name__ == "__main__":
    unittest.main()
