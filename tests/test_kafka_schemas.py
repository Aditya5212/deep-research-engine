"""Unit and contract-drift tests for the versioned Kafka EventSchemaRegistry."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "a2a-server" / "src"))

from a2a_server.events import KNOWN_EVENT_TYPES, SCHEMA_VERSION, SubagentEventPublisher  # noqa: E402
from src.core.events import (  # noqa: E402
    DEFAULT_DLQ_TOPIC,
    DEFAULT_TOPIC,
    DeadLetterEvent,
    EventType,
    ResearchEvent,
    ResearchEventBus,
)
from src.core.schemas import (  # noqa: E402
    DEFAULT_SCHEMA_VERSION,
    EventSchemaRegistry,
    SchemaCompatibilityError,
    UnsupportedSchemaVersionError,
    schema_registry,
)


class _FakeProducer:
    def __init__(self) -> None:
        self.sent: list[tuple[str, bytes, bytes | None]] = []

    async def send_and_wait(self, topic: str, value: bytes, key: bytes | None = None) -> None:
        self.sent.append((topic, value, key))


class _V1Payload(BaseModel):
    schema_version: str = "1.0"
    event_id: str
    thread_id: str
    message: str = ""


class _V11Compatible(BaseModel):
    schema_version: str = "1.1"
    event_id: str
    thread_id: str
    message: str = ""
    extra_tag: str = Field(default="")


class _V2BreakingNewRequired(BaseModel):
    schema_version: str = "2.0"
    event_id: str
    thread_id: str
    mandatory_new_field: str


class _V2BreakingRemovedField(BaseModel):
    schema_version: str = "2.0"
    event_id: str
    thread_id: str


class _V2BreakingTypeChange(BaseModel):
    schema_version: str = "2.0"
    event_id: int
    thread_id: str
    message: str = ""


class TestEventSchemaRegistry(unittest.TestCase):
    def test_default_subjects_registered_with_fingerprints(self) -> None:
        manifest = schema_registry.export_manifest()
        self.assertIn(DEFAULT_TOPIC, manifest["subjects"])
        self.assertIn(DEFAULT_DLQ_TOPIC, manifest["subjects"])

        reg = schema_registry.get(DEFAULT_TOPIC, DEFAULT_SCHEMA_VERSION)
        self.assertIsNotNone(reg)
        assert reg is not None
        self.assertEqual(len(reg.schema_id), 12)
        self.assertIn("properties", reg.json_schema)
        self.assertIn("schema_version", reg.json_schema["properties"])

    def test_subagent_and_orchestrator_contracts_stay_in_sync(self) -> None:
        self.assertEqual(SCHEMA_VERSION, DEFAULT_SCHEMA_VERSION)
        self.assertEqual(KNOWN_EVENT_TYPES, {e.value for e in EventType})

    def test_legacy_unversioned_event_defaults_to_v1(self) -> None:
        legacy = {
            "event_id": "legacy-1",
            "thread_id": "s-legacy",
            "event_type": "planning",
            "message": "no schema_version field",
        }
        ev = schema_registry.validate(DEFAULT_TOPIC, legacy)
        self.assertIsInstance(ev, ResearchEvent)
        self.assertEqual(ev.schema_version, "1.0")

    def test_unsupported_version_raises_typed_error(self) -> None:
        payload = {
            "schema_version": "9.9",
            "event_id": "future-1",
            "thread_id": "s-future",
            "event_type": "planning",
        }
        with self.assertRaises(UnsupportedSchemaVersionError):
            schema_registry.validate(DEFAULT_TOPIC, payload)

    def test_backward_compatibility_checks(self) -> None:
        reg = EventSchemaRegistry()
        reg.register("test.events", "1.0", _V1Payload)

        # Adding an optional field is compatible
        v11 = reg.register("test.events", "1.1", _V11Compatible, check_compatibility=True)
        self.assertEqual(v11.version, "1.1")

        # Adding a new required field is breaking
        with self.assertRaises(SchemaCompatibilityError):
            reg.register("test.events", "2.0", _V2BreakingNewRequired, check_compatibility=True)

        # Removing an existing field is breaking
        with self.assertRaises(SchemaCompatibilityError):
            reg.register("test.events", "2.0", _V2BreakingRemovedField, check_compatibility=True)

        # Changing a field's type is breaking
        with self.assertRaises(SchemaCompatibilityError):
            reg.register("test.events", "2.0", _V2BreakingTypeChange, check_compatibility=True)

    def test_dlq_envelope_includes_schema_version(self) -> None:
        dlq = DeadLetterEvent(
            original_topic=DEFAULT_TOPIC,
            raw_payload="{}",
            error_type="ValueError",
            error_message="bad",
            stage="consume",
        )
        self.assertEqual(dlq.schema_version, DEFAULT_SCHEMA_VERSION)
        parsed = schema_registry.validate(DEFAULT_DLQ_TOPIC, dlq.model_dump())
        self.assertIsInstance(parsed, DeadLetterEvent)


class TestSchemaEnforcementInBus(unittest.IsolatedAsyncioTestCase):
    async def test_unknown_schema_version_routes_to_dlq_without_crashing(self) -> None:
        bus = ResearchEventBus(topic="research.events", dlq_topic="research.events.dlq")
        producer = _FakeProducer()
        bus._producer = producer  # type: ignore[assignment]

        bad_ver_msg = SimpleNamespace(
            topic="research.events",
            partition=0,
            offset=42,
            key=b"s-ver",
            value=json.dumps(
                {
                    "schema_version": "9.9",
                    "thread_id": "s-ver",
                    "event_type": "planning",
                }
            ).encode("utf-8"),
        )
        self.assertFalse(await bus._handle_raw_message(bad_ver_msg))
        self.assertEqual(bus.dlq_count, 1)
        dlq_ev = bus.get_dlq_events()[0]
        self.assertEqual(dlq_ev.error_type, "UnsupportedSchemaVersionError")
        self.assertEqual(len(producer.sent), 1)
        self.assertEqual(producer.sent[0][0], "research.events.dlq")

        # Valid v1.0 event after unknown version still passes
        good_ev = ResearchEvent(thread_id="s-ver", event_type=EventType.PLANNING, message="ok")
        good_msg = SimpleNamespace(
            topic="research.events",
            partition=0,
            offset=43,
            key=b"s-ver",
            value=good_ev.to_kafka_bytes(),
        )
        self.assertTrue(await bus._handle_raw_message(good_msg))
        self.assertEqual(len(bus.get_recent("s-ver")), 1)

    async def test_subagent_stamps_schema_version_and_blocks_invalid_event_type(self) -> None:
        pub = SubagentEventPublisher(topic="research.events", dlq_topic="research.events.dlq")
        producer = _FakeProducer()
        pub._producer = producer  # type: ignore[assignment]

        # Valid emit stamps schema_version 1.0
        await pub.emit(
            thread_id="s-sub",
            run_id="r-1",
            domain="tech",
            event_type="tool_started",
            message="ok",
        )
        self.assertEqual(len(producer.sent), 1)
        sent_topic, sent_raw, _ = producer.sent[0]
        self.assertEqual(sent_topic, "research.events")
        decoded: dict[str, Any] = json.loads(sent_raw.decode("utf-8"))
        self.assertEqual(decoded["schema_version"], "1.0")

        # Invalid event_type rejected BEFORE hitting research.events and routed to DLQ
        await pub.emit(
            thread_id="s-sub",
            run_id="r-1",
            domain="tech",
            event_type="invented_event",
            message="bad contract",
        )
        self.assertEqual(pub.dlq_count, 1)
        self.assertEqual(producer.sent[-1][0], "research.events.dlq")
        dlq_payload = json.loads(producer.sent[-1][1].decode("utf-8"))
        self.assertEqual(dlq_payload["error_type"], "ValueError")
        self.assertEqual(dlq_payload["schema_version"], "1.0")


if __name__ == "__main__":
    unittest.main()
