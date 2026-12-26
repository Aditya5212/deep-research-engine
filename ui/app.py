"""Simple Streamlit UI for testing the Deep Research Engine over HTTP.

Run from the repo root:
    uv run --extra ui streamlit run ui/app.py
"""

from __future__ import annotations

import json
import os
import uuid
from typing import Any

import streamlit as st

from client import OrchestratorClient, OrchestratorClientError

DEFAULT_API_URL = os.getenv("ORCHESTRATOR_URL", "http://localhost:8000")

st.set_page_config(page_title="Deep Research Engine", page_icon="🔎", layout="wide")


def _reset_session() -> None:
    st.session_state["thread_id"] = f"session-{uuid.uuid4().hex[:8]}"
    st.session_state["messages"] = []
    st.session_state["pending_interrupts"] = []
    st.session_state["last_metadata"] = None
    st.session_state.pop("inspected_state", None)
    st.session_state.pop("inspected_history", None)


def _init_session_state() -> None:
    st.session_state.setdefault("api_url", DEFAULT_API_URL)
    st.session_state.setdefault("thread_id", f"session-{uuid.uuid4().hex[:8]}")
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("pending_interrupts", [])
    st.session_state.setdefault("last_metadata", None)


def _render_metadata(metadata: dict[str, Any] | None) -> None:
    if not metadata:
        return
    usage = metadata.get("usage") or {}
    with st.expander("Run metadata"):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Elapsed (s)", metadata.get("elapsed_s", 0.0))
        c2.metric("LLM calls", metadata.get("llm_calls", 0))
        c3.metric("Input tokens", usage.get("input_tokens", 0))
        c4.metric("Output tokens", usage.get("output_tokens", 0))
        tool_calls = metadata.get("tool_calls") or []
        if tool_calls:
            st.caption("Tool calls")
            st.json(tool_calls)


def _apply_agent_response(resp: dict[str, Any]) -> None:
    st.session_state["last_metadata"] = resp.get("metadata")
    if resp.get("interrupted"):
        st.session_state["pending_interrupts"] = resp.get("interrupts") or []
    else:
        st.session_state["pending_interrupts"] = []
        reply = resp.get("reply") or ""
        if reply:
            st.session_state["messages"].append({"role": "assistant", "content": reply})


def _render_hitl_panel(client: OrchestratorClient, thread_id: str) -> None:
    interrupts = st.session_state["pending_interrupts"]
    if not interrupts:
        return

    st.warning("Human-in-the-Loop approval required before continuing.")
    decisions: list[dict[str, Any]] = []
    parse_error = False

    with st.form(key=f"hitl-form-{thread_id}"):
        idx = 0
        for intr in interrupts:
            value = intr.get("value") or {}
            action_requests = value.get("action_requests") or []
            review_configs = value.get("review_configs") or []

            for i, req in enumerate(action_requests):
                cfg = review_configs[i] if i < len(review_configs) else {}
                allowed = cfg.get("allowed_decisions") or ["approve", "edit", "reject"]
                name = req.get("name", "unknown")
                args = req.get("args") or {}
                desc = req.get("description")

                st.markdown(f"**Action {idx + 1}: `{name}`**")
                if desc:
                    st.caption(desc)
                st.json(args)

                choice = st.radio(
                    f"Decision for `{name}`",
                    options=allowed,
                    horizontal=True,
                    key=f"hitl-choice-{thread_id}-{idx}",
                )

                if choice == "edit":
                    edited_text = st.text_area(
                        f"Edited JSON args for `{name}`",
                        value=json.dumps(args, indent=2),
                        key=f"hitl-args-{thread_id}-{idx}",
                    )
                    try:
                        edited_args = json.loads(edited_text)
                        decisions.append(
                            {
                                "type": "edit",
                                "edited_action": {"name": name, "args": edited_args},
                            }
                        )
                    except json.JSONDecodeError as exc:
                        st.error(f"Invalid JSON for `{name}`: {exc}")
                        parse_error = True
                elif choice == "reject":
                    reason = st.text_input(
                        f"Rejection reason for `{name}` (optional)",
                        key=f"hitl-reason-{thread_id}-{idx}",
                    )
                    decisions.append({"type": "reject", "message": reason or None})
                else:
                    decisions.append({"type": "approve"})

                idx += 1
                st.divider()

        submitted = st.form_submit_button("Submit Decisions", type="primary")

    if submitted and not parse_error:
        with st.spinner("Resuming agent..."):
            try:
                resp = client.resume(thread_id=thread_id, decisions=decisions)
            except OrchestratorClientError as exc:
                st.error(str(exc))
                return
        _apply_agent_response(resp)
        st.rerun()


def main() -> None:
    _init_session_state()

    with st.sidebar:
        st.title("🔎 Research Engine")
        api_url = st.text_input("Orchestrator URL", key="api_url")
        client = OrchestratorClient(base_url=api_url)

        if st.button("Check Backend Health", use_container_width=True):
            try:
                health = client.health()
                st.success(f"Online: {health}")
            except OrchestratorClientError as exc:
                st.error(str(exc))

        st.divider()
        thread_id = st.text_input("Session Thread ID", key="thread_id")
        col1, col2 = st.columns(2)
        col1.button("New Session", on_click=_reset_session, use_container_width=True)
        if col2.button("Sync Interrupts", use_container_width=True):
            try:
                st.session_state["pending_interrupts"] = client.get_interrupts(thread_id)
                st.rerun()
            except OrchestratorClientError as exc:
                st.error(str(exc))

        st.divider()
        if st.button("Inspect State", use_container_width=True):
            try:
                st.session_state["inspected_state"] = client.get_state(thread_id)
            except OrchestratorClientError as exc:
                st.error(str(exc))
        if st.button("Inspect History", use_container_width=True):
            try:
                st.session_state["inspected_history"] = client.get_history(thread_id)
            except OrchestratorClientError as exc:
                st.error(str(exc))

    st.header("Deep Research Chat")

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    _render_hitl_panel(client, thread_id)
    _render_metadata(st.session_state.get("last_metadata"))

    prompt = st.chat_input(
        "Ask a research question...",
        disabled=bool(st.session_state["pending_interrupts"]),
    )
    if prompt:
        st.session_state["messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.spinner("Researching..."):
            try:
                resp = client.chat(message=prompt, thread_id=thread_id)
            except OrchestratorClientError as exc:
                st.error(str(exc))
                return
        _apply_agent_response(resp)
        st.rerun()

    if "inspected_state" in st.session_state:
        with st.expander("Current Session State"):
            st.json(st.session_state["inspected_state"])
    if "inspected_history" in st.session_state:
        with st.expander("Session History"):
            st.json(st.session_state["inspected_history"])


if __name__ == "__main__":
    main()
