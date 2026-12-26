"""Kafka research event publisher for the standalone A2A sub-agent server."""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from collections import deque
from datetime import UTC, datetime
from typing import Any

from aiokafka import AIOKafkaProducer

from a2a_server.app_logger import get_logger

logger = get_logger("a2a.events")

DEFAULT_BOOTSTRAP = "localhost:9092"
DEFAULT_TOPIC = "research.events"
DEFAULT_DLQ_TOPIC = "research.events.dlq"
SCHEMA_VERSION = "1.0"
KNOWN_EVENT_TYPES = frozenset(
    {
        "run_started",
        "planning",
        "delegation_started",
        "subagent_started",
        "tool_started",
        "tool_finished",
        "tool_error",
        "hitl_required",
        "hitl_resolved",
        "subagent_completed",
        "synthesizing",
        "run_completed",
        "error",
    }
)
_DLQ_BUFFER_SIZE = 200
_MAX_DLQ_PAYLOAD_CHARS = 8192


def _truncate_payload(raw: bytes | str | None, max_chars: int = _MAX_DLQ_PAYLOAD_CHARS) -> str:
    """Safely convert a raw payload to a bounded string for DLQ storage."""
    if raw is None:
        return ""
    text = raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
    if len(text) > max_chars:
        return text[:max_chars] + "...[truncated]"
    return text


class SubagentEventPublisher:
    """Publishes structured sub-agent progress events to Kafka with DLQ capture on failure."""

    def __init__(
        self,
        bootstrap_servers: str | None = None,
        topic: str | None = None,
        dlq_topic: str | None = None,
    ) -> None:
        self.bootstrap_servers = bootstrap_servers or os.getenv(
            "KAFKA_BOOTSTRAP_SERVERS", DEFAULT_BOOTSTRAP
        )
        self.topic = topic or os.getenv("KAFKA_EVENTS_TOPIC", DEFAULT_TOPIC)
        self.dlq_topic = dlq_topic or os.getenv("KAFKA_DLQ_TOPIC", DEFAULT_DLQ_TOPIC)
        self._producer: AIOKafkaProducer | None = None
        self._lock = asyncio.Lock()
        self._dlq: deque[dict[str, Any]] = deque(maxlen=_DLQ_BUFFER_SIZE)
        self._dlq_total = 0

    @property
    def dlq_count(self) -> int:
        return len(self._dlq)

    @property
    def dlq_total(self) -> int:
        return self._dlq_total

    def get_dlq_events(self, limit: int = 50) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        return list(self._dlq)[-min(limit, _DLQ_BUFFER_SIZE) :]

    async def _record_dlq(
        self,
        *,
        key: str,
        raw_payload: str,
        error: Exception,
        source: str,
        send_to_kafka: bool = False,
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "dlq_id": uuid.uuid4().hex,
            "original_topic": self.topic,
            "partition": None,
            "offset": None,
            "key": key,
            "raw_payload": _truncate_payload(raw_payload),
            "error_type": type(error).__name__,
            "error_message": str(error),
            "stage": "publish",
            "source": source,
            "timestamp": datetime.now(UTC).isoformat(),
        }
        self._dlq.append(entry)
        self._dlq_total += 1
        logger.warning(
            "[EVENTS][DLQ] stage=publish error=%s source=%s dlq_topic=%s: %s",
            entry["error_type"],
            source,
            self.dlq_topic,
            entry["error_message"],
        )
        if send_to_kafka and self._producer is not None:
            try:
                await asyncio.wait_for(
                    self._producer.send_and_wait(
                        self.dlq_topic,
                        value=json.dumps(entry).encode("utf-8"),
                        key=(key or source).encode("utf-8"),
                    ),
                    timeout=1.5,
                )
            except Exception as dlq_exc:
                logger.warning(
                    "[EVENTS][DLQ] Failed to forward DLQ entry to Kafka (%s: %s)",
                    type(dlq_exc).__name__,
                    dlq_exc,
                )
        return entry

    async def start(self) -> None:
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
                logger.info(
                    "[EVENTS] Kafka producer connected (%s, topic=%s)",
                    self.bootstrap_servers,
                    self.topic,
                )
            except Exception as exc:
                logger.warning(
                    "[EVENTS] Kafka unavailable (%s: %s) — sub-agent events will log only",
                    type(exc).__name__,
                    exc,
                )
                self._producer = None

    async def stop(self) -> None:
        async with self._lock:
            if self._producer is not None:
                try:
                    await self._producer.stop()
                except Exception as exc:
                    logger.warning("[EVENTS] Kafka producer stop warning: %s", exc)
                finally:
                    self._producer = None

    async def emit(
        self,
        *,
        thread_id: str,
        run_id: str,
        domain: str,
        event_type: str,
        message: str = "",
        data: dict[str, Any] | None = None,
    ) -> None:
        """Emit a research event keyed by the orchestrator's thread_id."""
        if not thread_id or self._producer is None:
            return
        payload = {
            "schema_version": SCHEMA_VERSION,
            "event_id": uuid.uuid4().hex,
            "thread_id": thread_id,
            "run_id": run_id,
            "source": f"subagent:{domain}",
            "event_type": event_type,
            "message": message,
            "data": data if data is not None else {},
            "timestamp": datetime.now(UTC).isoformat(),
        }
        try:
            if event_type not in KNOWN_EVENT_TYPES:
                raise ValueError(
                    f"Unknown event_type {event_type!r} (schema v{SCHEMA_VERSION})"
                )
            if not isinstance(payload["data"], dict):
                raise TypeError(
                    f"Event data must be a dict, got {type(payload['data']).__name__}"
                )
            raw_bytes = json.dumps(payload).encode("utf-8")
            await self._producer.send_and_wait(
                self.topic,
                value=raw_bytes,
                key=thread_id.encode("utf-8"),
            )
        except Exception as exc:
            is_serialization_error = isinstance(exc, (TypeError, ValueError))
            await self._record_dlq(
                key=thread_id,
                raw_payload=repr(payload),
                error=exc,
                source=payload["source"],
                send_to_kafka=is_serialization_error,
            )


event_publisher = SubagentEventPublisher()
