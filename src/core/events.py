"""Typed research lifecycle events with Kafka publishing and in-memory SSE fallback."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from collections import deque
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from enum import Enum
from typing import Any

from aiokafka import AIOKafkaConsumer, AIOKafkaProducer
from pydantic import BaseModel, Field

logger = logging.getLogger("deep_research_engine.events")

DEFAULT_BOOTSTRAP = "localhost:9092"
DEFAULT_TOPIC = "research.events"
_RECENT_BUFFER_SIZE = 200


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


class ResearchEventBus:
    """Publishes research events to Kafka and fans out locally for instant SSE.

    Runs a single shared background Kafka consumer so SSE connections attach
    immediately with zero rebalance lag and receive remote A2A sub-agent events.
    """

    def __init__(
        self,
        bootstrap_servers: str | None = None,
        topic: str | None = None,
    ) -> None:
        self.bootstrap_servers = bootstrap_servers or os.getenv(
            "KAFKA_BOOTSTRAP_SERVERS", DEFAULT_BOOTSTRAP
        )
        self.topic = topic or os.getenv("KAFKA_EVENTS_TOPIC", DEFAULT_TOPIC)
        self._producer: AIOKafkaProducer | None = None
        self._consumer: AIOKafkaConsumer | None = None
        self._consumer_task: asyncio.Task[None] | None = None
        self._lock = asyncio.Lock()
        self._subscribers: dict[str, set[asyncio.Queue[ResearchEvent]]] = {}
        self._recent: dict[str, deque[ResearchEvent]] = {}
        self._seen_ids: dict[str, deque[str]] = {}

    @property
    def kafka_connected(self) -> bool:
        return self._producer is not None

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
                    auto_offset_reset="latest",
                    group_id=f"orchestrator-events-{uuid.uuid4().hex[:8]}",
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

    async def _consume_loop(self, consumer: AIOKafkaConsumer) -> None:
        try:
            async for msg in consumer:
                try:
                    payload = json.loads(msg.value.decode("utf-8"))
                    ev = ResearchEvent(**payload)
                    self._record_local(ev)
                except Exception as parse_exc:
                    logger.debug("[EVENTS] Skipping malformed Kafka event: %s", parse_exc)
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

    def _record_local(self, event: ResearchEvent) -> bool:
        """Record an event locally, deduplicating by event_id. Returns True if new."""
        seen = self._seen_ids.setdefault(event.thread_id, deque(maxlen=_RECENT_BUFFER_SIZE))
        if event.event_id in seen:
            return False
        seen.append(event.event_id)
        buf = self._recent.setdefault(event.thread_id, deque(maxlen=_RECENT_BUFFER_SIZE))
        buf.append(event)
        for q in list(self._subscribers.get(event.thread_id, ())):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                pass
        return True

    async def publish(self, event: ResearchEvent) -> None:
        """Publish an event to in-memory subscribers and Kafka (if connected)."""
        self._record_local(event)
        if self._producer is None:
            return
        try:
            await self._producer.send_and_wait(
                self.topic,
                value=event.to_kafka_bytes(),
                key=event.thread_id.encode("utf-8"),
            )
        except Exception as exc:
            logger.warning(
                "[EVENTS] Kafka publish failed (%s: %s) — event still delivered locally",
                type(exc).__name__,
                exc,
            )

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
