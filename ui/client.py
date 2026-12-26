"""Thin HTTP client for talking to the Deep Research Engine orchestrator API.

Keeps the Streamlit UI completely decoupled from backend services and packages.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import httpx


class OrchestratorClientError(RuntimeError):
    """Raised when a request to the orchestrator API fails."""


class OrchestratorClient:
    """Synchronous HTTP client for the FastAPI orchestrator endpoints."""

    def __init__(self, base_url: str = "http://localhost:8000", timeout: float = 180.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(
        self,
        method: str,
        path: str,
        *,
        json: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> Any:
        url = f"{self.base_url}{path}"
        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.request(method, url, json=json, params=params)
                response.raise_for_status()
                return response.json()
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text
            raise OrchestratorClientError(
                f"HTTP {exc.response.status_code} from {path}: {detail}"
            ) from exc
        except httpx.RequestError as exc:
            raise OrchestratorClientError(
                f"Could not reach orchestrator at {self.base_url}: {exc}"
            ) from exc

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def get_policy(self) -> dict[str, Any]:
        return self._request("GET", "/research/policy")

    def chat(
        self,
        message: str,
        thread_id: str,
        *,
        autonomy_level: str = "balanced",
        max_tool_calls: int = 8,
        include_tavily: bool = True,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/research/chat",
            json={
                "message": message,
                "thread_id": thread_id,
                "autonomy_level": autonomy_level,
                "max_tool_calls": max_tool_calls,
                "include_tavily": include_tavily,
            },
        )

    def get_events(self, thread_id: str, *, limit: int = 100) -> list[dict[str, Any]]:
        return self._request(
            "GET",
            f"/research/session/{thread_id}/events",
            params={"limit": limit},
        )

    def stream_events(self, thread_id: str, *, replay: bool = True) -> Iterator[dict[str, Any]]:
        """Yield parsed SSE events from GET /research/session/{thread_id}/stream."""
        url = f"{self.base_url}/research/session/{thread_id}/stream"
        try:
            with httpx.Client(timeout=None) as client:
                with client.stream("GET", url, params={"replay": str(replay).lower()}) as resp:
                    resp.raise_for_status()
                    for line in resp.iter_lines():
                        if line.startswith("data: "):
                            yield json.loads(line[6:])
        except httpx.HTTPError as exc:
            raise OrchestratorClientError(f"SSE stream error: {exc}") from exc

    def get_interrupts(self, thread_id: str) -> list[dict[str, Any]]:
        return self._request("GET", f"/research/session/{thread_id}/interrupts")

    def resume(
        self,
        thread_id: str,
        decisions: list[dict[str, Any]],
        *,
        context_id: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"decisions": decisions}
        if context_id:
            payload["context_id"] = context_id
        return self._request(
            "POST",
            f"/research/session/{thread_id}/resume",
            json=payload,
        )

    def get_state(self, thread_id: str) -> dict[str, Any]:
        return self._request("GET", f"/research/session/{thread_id}/state")

    def list_sessions(self, *, limit: int = 30) -> list[dict[str, Any]]:
        return self._request("GET", "/research/sessions", params={"limit": limit}).get(
            "sessions", []
        )

    def get_history(self, thread_id: str) -> list[dict[str, Any]]:
        return self._request("GET", f"/research/session/{thread_id}/history")

    # -- MCP Plugin management (proxied via orchestrator to A2A sub-agents) --

    def get_plugins(self) -> list[dict[str, Any]]:
        return self._request("GET", "/research/plugins").get("plugins", [])

    def connect_plugin(self, plugin_id: str) -> dict[str, Any]:
        return self._request("POST", f"/research/plugins/{plugin_id}/connect")

    def disconnect_plugin(self, plugin_id: str) -> dict[str, Any]:
        return self._request("POST", f"/research/plugins/{plugin_id}/disconnect")

    def add_custom_plugin(
        self,
        *,
        plugin_id: str,
        name: str,
        url: str,
        domains: list[str],
        description: str = "",
        auto_connect: bool = True,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/research/plugins/custom",
            json={
                "id": plugin_id,
                "name": name,
                "url": url,
                "domains": domains,
                "description": description,
                "auto_connect": auto_connect,
            },
        )

    def remove_custom_plugin(self, plugin_id: str) -> dict[str, Any]:
        return self._request("DELETE", f"/research/plugins/{plugin_id}")
