"""Unit tests for Kafka Dead Letter Queue (DLQ) handling in orchestrator and A2A publisher."""

from __future__ import annotations

import asyncio
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "a2a-server" / "src"))

from src.core.events import DeadLetterEvent, EventType, ResearchEvent, ResearchEventBus  # noqa: E402
from a2a_server.events import SubagentEventPublisher  # noqa: E402


class _FakeProducer:
    def __init__(self, *, fail_topics: set[str] | None = None, fail_exc: Exception | None = None) -> None:
        self.sent: list[tuple[str, bytes, bytes | None]] = []
        self.fail_topics = fail_topics or set()
        self.fail_exc = fail_exc or RuntimeError("broker error")

    async def send_and_wait(self, topic: str, value: bytes, key: bytes | None = None) -> None:
        if topic in self.fail_topics:
            raise self.fail_exc
        self.sent.append((topic, value, key))


class TestOrchestratorDLQ(unittest.IsolatedAsyncioTestCase):
    async def test_malformed_json_routed_to_dlq_and_valid_event_still_processed(self) -> None:
        bus = ResearchEventBus(topic="research.events", dlq_topic="research.events.dlq")
        producer = _FakeProducer()
        bus._producer = producer  # type: ignore[assignment]

        bad_msg = SimpleNamespace(
            topic="research.events",
            partition=0,
            offset=10,
            key=b"session-1",
            value=b"{not-valid-json",
        )
        ok = await bus._handle_raw_message(bad_msg)
        self.assertFalse(ok)
        self.assertEqual(bus.dlq_count, 1)
        self.assertEqual(bus.dlq_total, 1)

        dlq_ev = bus.get_dlq_events(limit=10)[0]
        self.assertEqual(dlq_ev.stage, "consume")
        self.assertEqual(dlq_ev.error_type, "JSONDecodeError")
        self.assertEqual(dlq_ev.offset, 10)
        self.assertEqual(dlq_ev.key, "session-1")
        self.assertEqual(dlq_ev.raw_payload, "{not-valid-json")

        # Forwarded to Kafka DLQ topic
        self.assertEqual(len(producer.sent), 1)
        topic, raw, key = producer.sent[0]
        self.assertEqual(topic, "research.events.dlq")
        self.assertEqual(key, b"session-1")
        forwarded = DeadLetterEvent(**json.loads(raw.decode("utf-8")))
        self.assertEqual(forwarded.dlq_id, dlq_ev.dlq_id)

        # Subsequent valid event still delivers cleanly
        valid_ev = ResearchEvent(
            thread_id="session-1",
            event_type=EventType.PLANNING,
            message="Planning search",
        )
        good_msg = SimpleNamespace(
            topic="research.events",
            partition=0,
            offset=11,
            key=b"session-1",
            value=valid_ev.to_kafka_bytes(),
        )
        self.assertTrue(await bus._handle_raw_message(good_msg))
        recent = bus.get_recent("session-1")
        self.assertEqual(len(recent), 1)
        self.assertEqual(recent[0].event_id, valid_ev.event_id)

    async def test_invalid_schema_and_non_object_and_bad_utf8_routed_to_dlq(self) -> None:
        bus = ResearchEventBus(topic="research.events", dlq_topic="research.events.dlq")
        producer = _FakeProducer()
        bus._producer = producer  # type: ignore[assignment]

        cases = [
            (b'{"thread_id": "s1", "event_type": "not_a_real_type"}', "ValidationError"),
            (b"[1, 2, 3]", "TypeError"),
            (b"\xff\xfe\x00bad", "UnicodeDecodeError"),
            (None, "ValueError"),
        ]
        for idx, (value, expected_error) in enumerate(cases):
            msg = SimpleNamespace(
                topic="research.events",
                partition=0,
                offset=idx,
                key=b"s1",
                value=value,
            )
            self.assertFalse(await bus._handle_raw_message(msg))
            self.assertEqual(bus.get_dlq_events(limit=10)[-1].error_type, expected_error)

        self.assertEqual(bus.dlq_total, len(cases))
        self.assertEqual(len(producer.sent), len(cases))

    async def test_publish_broker_failure_buffers_locally_without_recursive_send(self) -> None:
        bus = ResearchEventBus(topic="research.events", dlq_topic="research.events.dlq")
        producer = _FakeProducer(fail_topics={"research.events"})
        bus._producer = producer  # type: ignore[assignment]

        ev = ResearchEvent(
            thread_id="s-broker",
            event_type=EventType.TOOL_STARTED,
            message="Running tool",
        )
        await bus.publish(ev)

        # Delivered locally despite Kafka outage
        self.assertEqual(len(bus.get_recent("s-broker")), 1)
        # Buffered locally in DLQ, no secondary send to Kafka DLQ on broker error
        self.assertEqual(bus.dlq_count, 1)
        self.assertEqual(bus.get_dlq_events()[0].stage, "publish")
        self.assertEqual(producer.sent, [])

    async def test_publish_serialization_failure_forwards_to_dlq_topic(self) -> None:
        bus = ResearchEventBus(topic="research.events", dlq_topic="research.events.dlq")
        producer = _FakeProducer()
        bus._producer = producer  # type: ignore[assignment]

        ev = ResearchEvent(
            thread_id="s-ser",
            event_type=EventType.ERROR,
            message="bad payload",
            data={"unserializable": object()},
        )
        await bus.publish(ev)

        self.assertEqual(bus.dlq_count, 1)
        self.assertEqual(bus.get_dlq_events()[0].stage, "publish")
        self.assertEqual(len(producer.sent), 1)
        self.assertEqual(producer.sent[0][0], "research.events.dlq")


class TestSubagentDLQ(unittest.IsolatedAsyncioTestCase):
    async def test_subagent_serialization_error_forwards_to_dlq(self) -> None:
        pub = SubagentEventPublisher(topic="research.events", dlq_topic="research.events.dlq")
        producer = _FakeProducer()
        pub._producer = producer  # type: ignore[assignment]

        await pub.emit(
            thread_id="s-sub",
            run_id="r-1",
            domain="tech",
            event_type="tool_finished",
            data={"bad": object()},
        )
        self.assertEqual(pub.dlq_count, 1)
        self.assertEqual(pub.dlq_total, 1)
        self.assertEqual(len(producer.sent), 1)
        topic, raw, key = producer.sent[0]
        self.assertEqual(topic, "research.events.dlq")
        self.assertEqual(key, b"s-sub")
        decoded = json.loads(raw.decode("utf-8"))
        self.assertEqual(decoded["error_type"], "TypeError")
        self.assertEqual(decoded["source"], "subagent:tech")

    async def test_subagent_broker_failure_buffers_locally(self) -> None:
        pub = SubagentEventPublisher(topic="research.events", dlq_topic="research.events.dlq")
        producer = _FakeProducer(fail_topics={"research.events"})
        pub._producer = producer  # type: ignore[assignment]

        await pub.emit(
            thread_id="s-sub-down",
            run_id="r-2",
            domain="tech",
            event_type="tool_started",
            message="searching",
        )
        self.assertEqual(pub.dlq_count, 1)
        self.assertEqual(pub.get_dlq_events()[0]["stage"], "publish")
        self.assertEqual(producer.sent, [])

    async def test_payload_truncation(self) -> None:
        bus = ResearchEventBus(topic="research.events", dlq_topic="research.events.dlq")
        big_msg = SimpleNamespace(
            topic="research.events",
            partition=0,
            offset=99,
            key=b"big",
            value=b"x" * 20000,
        )
        self.assertFalse(await bus._handle_raw_message(big_msg))
        raw = bus.get_dlq_events()[0].raw_payload
        self.assertTrue(raw.endswith("...[truncated]"))
        self.assertLess(len(raw), 9000)


if __name__ == "__main__":
    unittest.main()
