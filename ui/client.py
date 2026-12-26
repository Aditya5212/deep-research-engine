"""Thin HTTP client for talking to the Deep Research Engine orchestrator API.

Keeps the Streamlit UI completely decoupled from backend services and packages.
"""

from __future__ import annotations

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

    def chat(self, message: str, thread_id: str) -> dict[str, Any]:
        return self._request(
            "POST",
            "/research/chat",
            json={"message": message, "thread_id": thread_id},
        )

    def get_interrupts(self, thread_id: str) -> list[dict[str, Any]]:
        return self._request("GET", f"/research/session/{thread_id}/interrupts")

    def resume(self, thread_id: str, decisions: list[dict[str, Any]]) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/research/session/{thread_id}/resume",
            json={"decisions": decisions},
        )

    def get_state(self, thread_id: str) -> dict[str, Any]:
        return self._request("GET", f"/research/session/{thread_id}/state")

    def get_history(self, thread_id: str) -> list[dict[str, Any]]:
        return self._request("GET", f"/research/session/{thread_id}/history")
