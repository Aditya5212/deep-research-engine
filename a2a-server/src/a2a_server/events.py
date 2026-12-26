"""Kafka research event publisher for the standalone A2A sub-agent server."""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from datetime import UTC, datetime
from typing import Any

from aiokafka import AIOKafkaProducer

from a2a_server.app_logger import get_logger

logger = get_logger("a2a.events")

DEFAULT_BOOTSTRAP = "localhost:9092"
DEFAULT_TOPIC = "research.events"


class SubagentEventPublisher:
    """Publishes structured sub-agent progress events to Kafka (graceful no-op if down)."""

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
        self._lock = asyncio.Lock()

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
            "event_id": uuid.uuid4().hex,
            "thread_id": thread_id,
            "run_id": run_id,
            "source": f"subagent:{domain}",
            "event_type": event_type,
            "message": message,
            "data": data or {},
            "timestamp": datetime.now(UTC).isoformat(),
        }
        try:
            await self._producer.send_and_wait(
                self.topic,
                value=json.dumps(payload).encode("utf-8"),
                key=thread_id.encode("utf-8"),
            )
        except Exception as exc:
            logger.debug("[EVENTS] Kafka emit skipped (%s: %s)", type(exc).__name__, exc)


event_publisher = SubagentEventPublisher()
