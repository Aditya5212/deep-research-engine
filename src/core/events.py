"""Typed research lifecycle events with Kafka publishing and in-memory SSE fallback."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from collections import OrderedDict, deque
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from enum import Enum
from typing import Any, Literal

from aiokafka import AIOKafkaConsumer, AIOKafkaProducer
from pydantic import BaseModel, Field

from src.core.idempotency import (
    DEFAULT_TTL_SECONDS,
    EventDeduplicator,
    InMemoryEventDeduplicator,
)
from src.core.schemas import (
    DEFAULT_SCHEMA_VERSION,
    EventSchemaRegistry,
    schema_registry,
)

logger = logging.getLogger("deep_research_engine.events")

DEFAULT_BOOTSTRAP = "localhost:9092"
DEFAULT_TOPIC = "research.events"
DEFAULT_DLQ_TOPIC = "research.events.dlq"
_RECENT_BUFFER_SIZE = 200
_DLQ_BUFFER_SIZE = 200
_MAX_DLQ_PAYLOAD_CHARS = 8192


def _truncate_payload(raw: bytes | str | None, max_chars: int = _MAX_DLQ_PAYLOAD_CHARS) -> str:
    """Safely convert a raw Kafka payload to a bounded UTF-8 string for DLQ storage."""
    if raw is None:
        return ""
    text = raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
    if len(text) > max_chars:
        return text[:max_chars] + "...[truncated]"
    return text


class EventType(str, Enum):
    RUN_STARTED = "run_started"
    PLANNING = "planning"
    DELEGATION_STARTED = "delegation_started"
    SUBAGENT_STARTED = "subagent_started"
    TOOL_STARTED = "tool_started"
    TOOL_FINISHED = "tool_finished"
    TOOL_ERROR = "tool_error"
    HITL_REQUIRED = "hitl_required"
    HITL_RESOLVED = "hitl_resolved"
    SUBAGENT_COMPLETED = "subagent_completed"
    SYNTHESIZING = "synthesizing"
    RUN_COMPLETED = "run_completed"
    ERROR = "error"


class ResearchEvent(BaseModel):
    """Structured event emitted across orchestrator and A2A sub-agents."""

    schema_version: str = Field(default=DEFAULT_SCHEMA_VERSION)
    event_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    thread_id: str
    run_id: str = ""
    source: str = "orchestrator"
    event_type: EventType
    message: str = ""
    data: dict[str, Any] = Field(default_factory=dict)
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_kafka_bytes(self) -> bytes:
        return self.model_dump_json().encode("utf-8")

    def to_sse(self) -> str:
        return f"event: {self.event_type.value}\ndata: {self.model_dump_json()}\n\n"


class DeadLetterEvent(BaseModel):
    """Envelope for malformed or failed Kafka events routed to the Dead Letter Queue."""

    schema_version: str = Field(default=DEFAULT_SCHEMA_VERSION)
    dlq_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    original_topic: str
    partition: int | None = None
    offset: int | None = None
    key: str | None = None
    raw_payload: str
    error_type: str
    error_message: str
    stage: Literal["consume", "publish"]
    source: str = "orchestrator"
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_kafka_bytes(self) -> bytes:
        return self.model_dump_json().encode("utf-8")


# Register built-in event contracts on the embedded schema registry.
schema_registry.register(
    DEFAULT_TOPIC,
    DEFAULT_SCHEMA_VERSION,
    ResearchEvent,
    description="Research lifecycle event emitted by orchestrator and A2A sub-agents.",
)
schema_registry.register(
    DEFAULT_DLQ_TOPIC,
    DEFAULT_SCHEMA_VERSION,
    DeadLetterEvent,
    description="Dead Letter Queue envelope for malformed or failed Kafka events.",
)


class ResearchEventBus:
    """Publishes research events to Kafka and fans out locally for instant SSE.

    Runs a single shared background Kafka consumer so SSE connections attach
    immediately with zero rebalance lag and receive remote A2A sub-agent events.
    Malformed or unprocessable events are routed to a Dead Letter Queue topic
    (plus a bounded in-memory buffer) instead of being silently dropped.
    """

    def __init__(
        self,
        bootstrap_servers: str | None = None,
        topic: str | None = None,
        dlq_topic: str | None = None,
        deduplicator: EventDeduplicator | None = None,
        consumer_group: str | None = None,
        auto_offset_reset: str | None = None,
        registry: EventSchemaRegistry | None = None,
        schema_subject: str = DEFAULT_TOPIC,
    ) -> None:
        self.bootstrap_servers = bootstrap_servers or os.getenv(
            "KAFKA_BOOTSTRAP_SERVERS", DEFAULT_BOOTSTRAP
        )
        self.topic = topic or os.getenv("KAFKA_EVENTS_TOPIC", DEFAULT_TOPIC)
        self.dlq_topic = dlq_topic or os.getenv("KAFKA_DLQ_TOPIC", DEFAULT_DLQ_TOPIC)
        self._schema_registry = registry or schema_registry
        self._schema_subject = schema_subject
        configured_group = (
            consumer_group
            if consumer_group is not None
            else os.getenv("KAFKA_CONSUMER_GROUP", "").strip()
        )
        self._stable_consumer_group = bool(configured_group)
        self.consumer_group = configured_group or f"orchestrator-events-{uuid.uuid4().hex[:8]}"
        self.auto_offset_reset = auto_offset_reset or os.getenv(
            "KAFKA_AUTO_OFFSET_RESET", "latest"
        )
        ttl_raw = os.getenv("EVENT_DEDUP_TTL_SECONDS", str(DEFAULT_TTL_SECONDS))
        try:
            ttl_seconds = float(ttl_raw)
        except ValueError:
            ttl_seconds = float(DEFAULT_TTL_SECONDS)
        self._deduplicator: EventDeduplicator = deduplicator or InMemoryEventDeduplicator(
            ttl_seconds=ttl_seconds
        )
        self._producer: AIOKafkaProducer | None = None
        self._consumer: AIOKafkaConsumer | None = None
        self._consumer_task: asyncio.Task[None] | None = None
        self._lock = asyncio.Lock()
        self._subscribers: dict[str, set[asyncio.Queue[ResearchEvent]]] = {}
        self._recent: dict[str, deque[ResearchEvent]] = {}
        self._self_published: OrderedDict[str, None] = OrderedDict()
        self._loopback_skipped = 0
        self._events_processed = 0
        self._dlq: deque[DeadLetterEvent] = deque(maxlen=_DLQ_BUFFER_SIZE)
        self._dlq_total = 0

    def set_deduplicator(self, deduplicator: EventDeduplicator) -> None:
        """Swap in a durable deduplicator (e.g. PostgresEventDeduplicator) at startup."""
        self._deduplicator = deduplicator

    @property
    def kafka_connected(self) -> bool:
        return self._producer is not None

    @property
    def dlq_count(self) -> int:
        return len(self._dlq)

    @property
    def dlq_total(self) -> int:
        return self._dlq_total

    def idempotency_stats(self) -> dict[str, Any]:
        stats: dict[str, Any] = {
            "backend": self._deduplicator.backend,
            "events_processed": self._events_processed,
            "claimed_count": self._deduplicator.claimed_count,
            "duplicates_skipped": self._deduplicator.duplicates_skipped,
            "loopback_skipped": self._loopback_skipped,
            "stable_consumer_group": self._stable_consumer_group,
            "auto_offset_reset": self.auto_offset_reset,
        }
        fallback_hits = getattr(self._deduplicator, "fallback_hits", None)
        if fallback_hits is not None:
            stats["fallback_hits"] = fallback_hits
        return stats

    async def start(self) -> None:
        """Start the Kafka producer and shared consumer; falls back to in-memory if down."""
        async with self._lock:
            if self._producer is not None:
                return
            try:
                producer = AIOKafkaProducer(
                    bootstrap_servers=self.bootstrap_servers,
                    request_timeout_ms=5000,
                )
                await asyncio.wait_for(producer.start(), timeout=5.0)
                self._producer = producer

                consumer = AIOKafkaConsumer(
                    self.topic,
                    bootstrap_servers=self.bootstrap_servers,
                    auto_offset_reset=self.auto_offset_reset,
                    group_id=self.consumer_group,
                    enable_auto_commit=False,
                    request_timeout_ms=15000,
                )
                try:
                    await asyncio.wait_for(consumer.start(), timeout=15.0)
                except Exception:
                    try:
                        await consumer.stop()
                    except Exception:
                        pass
                    raise
                self._consumer = consumer
                self._consumer_task = asyncio.create_task(self._consume_loop(consumer))

                logger.info(
                    "[EVENTS] Kafka producer & shared consumer connected (%s, topic=%s)",
                    self.bootstrap_servers,
                    self.topic,
                )
            except Exception as exc:
                logger.warning(
                    "[EVENTS] Kafka unavailable (%s: %s) — using in-memory stream fallback",
                    type(exc).__name__,
                    exc,
                )
                await self._stop_unlocked()

    async def _record_dlq(
        self,
        dlq_event: DeadLetterEvent,
        *,
        send_to_kafka: bool = True,
    ) -> None:
        """Buffer a dead-lettered event locally and optionally publish it to the DLQ topic."""
        self._dlq.append(dlq_event)
        self._dlq_total += 1
        logger.warning(
            "[EVENTS][DLQ] stage=%s error=%s topic=%s partition=%s offset=%s dlq_topic=%s: %s",
            dlq_event.stage,
            dlq_event.error_type,
            dlq_event.original_topic,
            dlq_event.partition,
            dlq_event.offset,
            self.dlq_topic,
            dlq_event.error_message,
        )
        if not send_to_kafka or self._producer is None:
            return
        if dlq_event.original_topic == self.dlq_topic:
            return
        try:
            await asyncio.wait_for(
                self._producer.send_and_wait(
                    self.dlq_topic,
                    value=dlq_event.to_kafka_bytes(),
                    key=(dlq_event.key or dlq_event.source).encode("utf-8"),
                ),
                timeout=3.0,
            )
        except Exception as dlq_exc:
            logger.warning(
                "[EVENTS][DLQ] Failed to forward DLQ event to Kafka (%s: %s)",
                type(dlq_exc).__name__,
                dlq_exc,
            )

    async def _handle_raw_message(self, msg: Any) -> bool:
        """Decode, validate, and record a raw Kafka message; dead-letter on any failure.

        Returns True if the event was processed successfully, False if routed to DLQ.
        """
        raw_value = getattr(msg, "value", None)
        raw_key = getattr(msg, "key", None)
        key_str = (
            raw_key.decode("utf-8", errors="replace")
            if isinstance(raw_key, (bytes, bytearray))
            else (str(raw_key) if raw_key is not None else None)
        )
        try:
            if raw_value is None:
                raise ValueError("Kafka message value is None")
            decoded = (
                raw_value.decode("utf-8")
                if isinstance(raw_value, (bytes, bytearray))
                else str(raw_value)
            )
            payload = json.loads(decoded)
            if not isinstance(payload, dict):
                raise TypeError(
                    f"Expected JSON object payload, got {type(payload).__name__}"
                )
            ev = self._schema_registry.validate(self._schema_subject, payload)
            assert isinstance(ev, ResearchEvent)
            await self._claim_and_record(ev, origin="kafka_consume")
            return True
        except Exception as parse_exc:
            dlq_event = DeadLetterEvent(
                original_topic=getattr(msg, "topic", self.topic),
                partition=getattr(msg, "partition", None),
                offset=getattr(msg, "offset", None),
                key=key_str,
                raw_payload=_truncate_payload(raw_value),
                error_type=type(parse_exc).__name__,
                error_message=str(parse_exc),
                stage="consume",
                source="orchestrator",
            )
            await self._record_dlq(dlq_event, send_to_kafka=True)
            return False

    async def _consume_loop(self, consumer: AIOKafkaConsumer) -> None:
        try:
            async for msg in consumer:
                await self._handle_raw_message(msg)
                # Commit after processing or DLQ routing so restarts resume cleanly
                # without replaying poison messages endlessly.
                if self._stable_consumer_group:
                    try:
                        await consumer.commit()
                    except Exception as commit_exc:
                        logger.debug(
                            "[EVENTS] Kafka offset commit warning (%s: %s)",
                            type(commit_exc).__name__,
                            commit_exc,
                        )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("[EVENTS] Kafka consumer loop stopped (%s: %s)", type(exc).__name__, exc)

    async def _stop_unlocked(self) -> None:
        if self._consumer_task is not None:
            self._consumer_task.cancel()
            try:
                await self._consumer_task
            except (asyncio.CancelledError, Exception):
                pass
            self._consumer_task = None
        if self._consumer is not None:
            try:
                await self._consumer.stop()
            except Exception:
                pass
            self._consumer = None
        if self._producer is not None:
            try:
                await self._producer.stop()
            except Exception as exc:
                logger.warning("[EVENTS] Kafka producer stop warning: %s", exc)
            self._producer = None

    async def stop(self) -> None:
        """Close Kafka producer and shared consumer cleanly."""
        async with self._lock:
            await self._stop_unlocked()

    def _mark_self_published(self, event_id: str) -> None:
        if not event_id:
            return
        self._self_published[event_id] = None
        self._self_published.move_to_end(event_id)
        while len(self._self_published) > 2000:
            self._self_published.popitem(last=False)

    def _fan_out_local(self, event: ResearchEvent) -> None:
        """Store an accepted event in the per-thread buffer and push to SSE queues."""
        buf = self._recent.setdefault(event.thread_id, deque(maxlen=_RECENT_BUFFER_SIZE))
        buf.append(event)
        self._events_processed += 1
        for q in list(self._subscribers.get(event.thread_id, ())):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                pass

    async def _claim_and_record(
        self,
        event: ResearchEvent,
        *,
        origin: Literal["local_publish", "kafka_consume"],
    ) -> bool:
        """Claim ``event.event_id`` idempotently and fan out locally only if new."""
        if origin == "kafka_consume" and event.event_id in self._self_published:
            self._loopback_skipped += 1
            return False
        if origin == "local_publish":
            self._mark_self_published(event.event_id)
        claimed = await self._deduplicator.claim(
            event.event_id,
            event.thread_id,
            event.source,
        )
        if not claimed:
            if origin == "kafka_consume":
                logger.debug(
                    "[EVENTS][IDEMPOTENCY] Skipping duplicate event_id=%s thread=%s backend=%s",
                    event.event_id,
                    event.thread_id,
                    self._deduplicator.backend,
                )
            return False
        self._fan_out_local(event)
        return True

    async def publish(self, event: ResearchEvent) -> None:
        """Publish an event to in-memory subscribers and Kafka (if connected)."""
        await self._claim_and_record(event, origin="local_publish")
        if self._producer is None:
            return
        try:
            raw_bytes = event.to_kafka_bytes()
            await self._producer.send_and_wait(
                self.topic,
                value=raw_bytes,
                key=event.thread_id.encode("utf-8"),
            )
        except Exception as exc:
            logger.warning(
                "[EVENTS] Kafka publish failed (%s: %s) — event still delivered locally",
                type(exc).__name__,
                exc,
            )
            is_serialization_error = isinstance(exc, (TypeError, ValueError))
            dlq_event = DeadLetterEvent(
                original_topic=self.topic,
                key=event.thread_id,
                raw_payload=_truncate_payload(repr(event.model_dump())),
                error_type=type(exc).__name__,
                error_message=str(exc),
                stage="publish",
                source=event.source,
            )
            await self._record_dlq(dlq_event, send_to_kafka=is_serialization_error)

    def get_dlq_events(self, limit: int = 50) -> list[DeadLetterEvent]:
        """Return recent dead-lettered events captured by this event bus."""
        if limit <= 0:
            return []
        return list(self._dlq)[-min(limit, _DLQ_BUFFER_SIZE) :]

    def get_recent(self, thread_id: str, limit: int = 50) -> list[ResearchEvent]:
        """Return recent events recorded for a thread."""
        buf = self._recent.get(thread_id)
        if not buf:
            return []
        return list(buf)[-limit:]

    async def subscribe(
        self,
        thread_id: str,
        *,
        replay_recent: bool = True,
    ) -> AsyncGenerator[ResearchEvent, None]:
        """Yield events for a thread from the local fan-out fed by the shared Kafka consumer."""
        queue: asyncio.Queue[ResearchEvent] = asyncio.Queue(maxsize=256)
        self._subscribers.setdefault(thread_id, set()).add(queue)
        seen_local: set[str] = set()
        try:
            if replay_recent:
                for ev in self.get_recent(thread_id):
                    if ev.event_id not in seen_local:
                        seen_local.add(ev.event_id)
                        yield ev

            while True:
                ev = await queue.get()
                if ev.event_id in seen_local:
                    continue
                seen_local.add(ev.event_id)
                yield ev
        finally:
            subs = self._subscribers.get(thread_id)
            if subs:
                subs.discard(queue)
                if not subs:
                    self._subscribers.pop(thread_id, None)


event_bus = ResearchEventBus()
