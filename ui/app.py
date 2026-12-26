"""Streamlit UI for the Deep Research Engine (HTTP-only, decoupled from backend).

Run from the repo root:
    uv run --extra ui streamlit run ui/app.py
"""

from __future__ import annotations

import json
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import streamlit as st

from client import OrchestratorClient, OrchestratorClientError
from reports import build_markdown_export, extract_sources, make_report_filename

DEFAULT_API_URL = os.getenv("ORCHESTRATOR_URL", "http://localhost:8000")

FALLBACK_AUTONOMY_OPTIONS = [
    {
        "value": "supervised",
        "label": "Supervised (Always Ask)",
        "description": "Asks approval before every delegation and every sub-agent tool call.",
    },
    {
        "value": "balanced",
        "label": "Balanced (Default)",
        "description": "Asks before delegating and before expensive/broad tools (extract/crawl).",
    },
    {
        "value": "autonomous",
        "label": "Autonomous (Auto-Proceed)",
        "description": "Auto-approves within budget; pauses only for broad crawls.",
    },
]

EVENT_ICONS: dict[str, str] = {
    "run_started": "🚀",
    "planning": "🧠",
    "delegation_started": "📤",
    "subagent_started": "🤖",
    "tool_started": "🔧",
    "tool_finished": "✅",
    "tool_error": "⚠️",
    "hitl_required": "🛑",
    "hitl_resolved": "👍",
    "subagent_completed": "📦",
    "synthesizing": "📝",
    "run_completed": "🏁",
    "error": "❌",
}

st.set_page_config(page_title="Deep Research Engine", page_icon="🔎", layout="wide")


def _reset_session() -> None:
    st.session_state["thread_id"] = f"session-{uuid.uuid4().hex[:8]}"
    st.session_state["messages"] = []
    st.session_state["pending_interrupts"] = []
    st.session_state["last_metadata"] = None
    st.session_state["events"] = []
    st.session_state.pop("active_session_title", None)
    st.session_state.pop("inspected_state", None)
    st.session_state.pop("inspected_history", None)


def _extract_chat_messages(raw_messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Convert serialized LangGraph messages into clean chat bubbles (human & final ai)."""
    bubbles: list[dict[str, str]] = []
    for msg in raw_messages:
        mtype = msg.get("type", "")
        content = msg.get("content", "")
        if isinstance(content, list):
            content = " ".join(
                block.get("text", "") if isinstance(block, dict) else str(block)
                for block in content
            )
        text = str(content).strip()
        if not text:
            continue
        if mtype == "human":
            bubbles.append({"role": "user", "content": text})
        elif mtype == "ai" and not msg.get("tool_calls"):
            bubbles.append({"role": "assistant", "content": text})
    return bubbles


def _load_session_callback(api_url: str, target_thread_id: str, title: str = "") -> None:
    """Switch active session and hydrate messages, interrupts, and events before widgets render."""
    client = OrchestratorClient(base_url=api_url)
    st.session_state["thread_id"] = target_thread_id
    st.session_state["active_session_title"] = title or target_thread_id
    st.session_state["last_metadata"] = None
    st.session_state.pop("inspected_state", None)
    st.session_state.pop("inspected_history", None)
    try:
        state = client.get_state(target_thread_id)
        raw_msgs = (state.get("values") or {}).get("messages") or []
        st.session_state["messages"] = _extract_chat_messages(raw_msgs)
        st.session_state["pending_interrupts"] = client.get_interrupts(target_thread_id)
        st.session_state["events"] = client.get_events(target_thread_id, limit=100)
        st.session_state.pop("session_load_error", None)
    except OrchestratorClientError as exc:
        st.session_state["session_load_error"] = str(exc)


def _render_previous_sessions(client: OrchestratorClient, api_url: str, current_tid: str) -> None:
    st.subheader("Previous Sessions")
    if st.session_state.get("session_load_error"):
        st.error(st.session_state["session_load_error"])
    try:
        sessions = client.list_sessions(limit=20)
    except OrchestratorClientError as exc:
        st.caption(f"Sessions unavailable: {exc}")
        return

    if not sessions:
        st.caption("No saved sessions yet.")
        return

    for s in sessions:
        tid = s.get("thread_id", "")
        title = s.get("title") or tid
        count = s.get("message_count", 0)
        short = (title[:34] + "…") if len(title) > 35 else title
        prefix = "▶ " if tid == current_tid else ""
        label = f"{prefix}{short}"
        st.button(
            label,
            key=f"load-session-{tid}",
            help=f"{tid} · {count} messages · {s.get('updated_at') or ''}",
            on_click=_load_session_callback,
            args=(api_url, tid, title),
            use_container_width=True,
            disabled=(tid == current_tid),
        )


def _init_session_state() -> None:
    st.session_state.setdefault("api_url", DEFAULT_API_URL)
    st.session_state.setdefault("thread_id", f"session-{uuid.uuid4().hex[:8]}")
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("pending_interrupts", [])
    st.session_state.setdefault("last_metadata", None)
    st.session_state.setdefault("events", [])
    st.session_state.setdefault("autonomy_level", "balanced")
    st.session_state.setdefault("max_tool_calls", 4)
    st.session_state.setdefault("include_tavily", True)


def _format_event(ev: dict[str, Any]) -> str:
    ev_type = ev.get("event_type", "event")
    icon = EVENT_ICONS.get(ev_type, "•")
    source = ev.get("source", "orchestrator")
    msg = ev.get("message") or ev_type
    return f"{icon} **`[{source}]`** {msg}"


def _run_with_live_events(
    client: OrchestratorClient,
    thread_id: str,
    label: str,
    fn,
) -> dict[str, Any] | None:
    """Execute a blocking orchestrator call while rendering progressive events live."""
    seen_ids: set[str] = {
        e.get("event_id", "") for e in st.session_state.get("events", [])
    }
    collected: list[dict[str, Any]] = list(st.session_state.get("events", []))

    with st.status(label, expanded=True) as status:
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(fn)
            while not future.done():
                try:
                    latest = client.get_events(thread_id, limit=100)
                    for ev in latest:
                        eid = ev.get("event_id", "")
                        if eid and eid not in seen_ids:
                            seen_ids.add(eid)
                            collected.append(ev)
                            st.markdown(_format_event(ev))
                except OrchestratorClientError:
                    pass
                time.sleep(0.35)

            # Final drain after completion so the last event always renders.
            try:
                latest = client.get_events(thread_id, limit=100)
                for ev in latest:
                    eid = ev.get("event_id", "")
                    if eid and eid not in seen_ids:
                        seen_ids.add(eid)
                        collected.append(ev)
                        st.markdown(_format_event(ev))
            except OrchestratorClientError:
                pass

            try:
                resp = future.result()
            except OrchestratorClientError as exc:
                status.update(label="Request failed", state="error", expanded=True)
                st.error(str(exc))
                st.session_state["events"] = collected
                return None

        st.session_state["events"] = collected
        if resp.get("interrupted"):
            status.update(label="Paused — awaiting human approval", state="running", expanded=True)
        else:
            status.update(label="Completed", state="complete", expanded=False)
        return resp


def _render_report_actions(
    content: str,
    *,
    msg_index: int,
    thread_id: str,
    session_title: str | None,
    autonomy_level: str,
    max_tool_calls: int,
    metadata: dict[str, Any] | None,
    events: list[dict[str, Any]] | None,
) -> None:
    """Render clickable source cards and a one-click Markdown (.md) report download."""
    sources = extract_sources(content)
    if not sources and len(content) < 200:
        return

    if sources:
        with st.expander(f"Source Cards ({len(sources)})", expanded=False):
            cols = st.columns(2)
            for idx, src in enumerate(sources):
                with cols[idx % 2]:
                    with st.container(border=True):
                        st.caption(src["badge"])
                        st.markdown(f"[{src['title']}]({src['url']})")

    md_bytes = build_markdown_export(
        report_body=content,
        thread_id=thread_id,
        session_title=session_title,
        autonomy_level=autonomy_level,
        max_tool_calls=max_tool_calls,
        metadata=metadata,
        events=events,
    ).encode("utf-8")
    st.download_button(
        label="Download Report (.md)",
        data=md_bytes,
        file_name=make_report_filename(session_title, thread_id),
        mime="text/markdown",
        key=f"download-md-{thread_id}-{msg_index}",
    )


def _render_event_timeline(events: list[dict[str, Any]]) -> None:
    if not events:
        return
    with st.expander(f"Event Timeline ({len(events)} events)", expanded=False):
        for ev in events:
            st.markdown(_format_event(ev))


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

    # Group decisions by target (first interrupt source; orchestrator vs sub-agent context_id).
    target_source = interrupts[0].get("source", "orchestrator")
    target_context_id = interrupts[0].get("context_id")
    badge = (
        f"Sub-Agent (`{target_source}`, context=`{target_context_id}`)"
        if target_source != "orchestrator"
        else "Orchestrator"
    )
    st.warning(f"🛑 Human-in-the-Loop approval required — **{badge}**")

    # Show only interrupts belonging to the active target so decisions map 1:1 cleanly.
    active_interrupts = [
        i
        for i in interrupts
        if i.get("source", "orchestrator") == target_source
        and i.get("context_id") == target_context_id
    ]
    if len(interrupts) > len(active_interrupts):
        st.caption(
            f"{len(interrupts) - len(active_interrupts)} additional interrupt(s) queued after this approval."
        )

    decisions: list[dict[str, Any]] = []
    parse_error = False

    with st.form(key=f"hitl-form-{thread_id}-{target_source}-{target_context_id}"):
        idx = 0
        for intr in active_interrupts:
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
                    key=f"hitl-choice-{thread_id}-{target_context_id}-{idx}",
                )

                if choice == "edit":
                    edited_text = st.text_area(
                        f"Edited JSON args for `{name}`",
                        value=json.dumps(args, indent=2),
                        key=f"hitl-args-{thread_id}-{target_context_id}-{idx}",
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
                        key=f"hitl-reason-{thread_id}-{target_context_id}-{idx}",
                    )
                    decisions.append({"type": "reject", "message": reason or None})
                else:
                    decisions.append({"type": "approve"})

                idx += 1
                st.divider()

        submitted = st.form_submit_button("Submit Decisions", type="primary")

    if submitted and not parse_error:
        resp = _run_with_live_events(
            client,
            thread_id,
            f"Resuming {badge}...",
            lambda: client.resume(
                thread_id=thread_id,
                decisions=decisions,
                context_id=target_context_id,
            ),
        )
        if resp is None:
            return
        _apply_agent_response(resp)
        st.rerun()


def _render_plugins_sidebar(client: OrchestratorClient) -> None:
    st.subheader("MCP Plugins")
    try:
        plugins = client.get_plugins()
    except OrchestratorClientError as exc:
        st.caption(f"Plugins unavailable: {exc}")
        return

    for p in plugins:
        pid = p.get("id", "")
        name = p.get("name", pid)
        connected = bool(p.get("connected", False))
        free = bool(p.get("free", True))
        tools = p.get("tools") or []
        tier = "FREE" if free else "PAID"
        status_dot = "🟢" if connected else "⚪"
        c1, c2 = st.columns([3, 2])
        c1.markdown(f"{status_dot} **{name}** `{tier}`")
        if tools:
            c1.caption(f"{len(tools)} tools · {', '.join(p.get('domains', []))}")
        if p.get("error"):
            c1.caption(f"⚠️ {p['error'][:80]}")
        btn_label = "Disconnect" if connected else "Connect"
        if c2.button(btn_label, key=f"plugin-toggle-{pid}", use_container_width=True):
            try:
                if connected:
                    client.disconnect_plugin(pid)
                else:
                    client.connect_plugin(pid)
                st.rerun()
            except OrchestratorClientError as exc:
                st.error(str(exc))

    with st.expander("Add Custom MCP Plugin"):
        with st.form("custom-plugin-form", clear_on_submit=True):
            cp_id = st.text_input("Plugin ID", placeholder="e.g. pubmed")
            cp_name = st.text_input("Display Name", placeholder="e.g. PubMed")
            cp_url = st.text_input("Streamable HTTP URL", placeholder="http://localhost:8005/mcp")
            cp_domains = st.multiselect(
                "Domains",
                options=["tech", "finance", "medical", "legal", "general"],
                default=["general"],
            )
            if st.form_submit_button("Add & Connect", use_container_width=True):
                if cp_id and cp_url:
                    try:
                        client.add_custom_plugin(
                            plugin_id=cp_id,
                            name=cp_name or cp_id,
                            url=cp_url,
                            domains=cp_domains or ["general"],
                        )
                        st.rerun()
                    except OrchestratorClientError as exc:
                        st.error(str(exc))
                else:
                    st.warning("Provide both Plugin ID and URL.")


def main() -> None:
    _init_session_state()

    with st.sidebar:
        st.title("🔎 Research Engine")
        api_url = st.text_input("Orchestrator URL", key="api_url")
        client = OrchestratorClient(base_url=api_url)

        policy: dict[str, Any] = {}
        try:
            policy = client.get_policy()
            kafka_ok = policy.get("kafka_connected", False)
            topic = policy.get("kafka_topic", "research.events")
            if kafka_ok:
                st.caption(f"🟢 Kafka connected (`{topic}`)")
            else:
                st.caption("🟡 Kafka offline — in-memory event fallback")
        except OrchestratorClientError:
            st.caption("🔴 Orchestrator unreachable")

        if st.button("Check Backend Health", use_container_width=True):
            try:
                health = client.health()
                st.success(f"Online: {health}")
            except OrchestratorClientError as exc:
                st.error(str(exc))

        st.divider()
        st.subheader("Autonomy & Budget")
        options = policy.get("autonomy_levels") or FALLBACK_AUTONOMY_OPTIONS
        values = [o["value"] for o in options]
        labels = {o["value"]: o["label"] for o in options}
        descs = {o["value"]: o["description"] for o in options}

        if st.session_state["autonomy_level"] not in values:
            st.session_state["autonomy_level"] = values[0]

        autonomy_level = st.selectbox(
            "Autonomy Level",
            options=values,
            format_func=lambda v: labels.get(v, v),
            key="autonomy_level",
        )
        st.caption(descs.get(autonomy_level, ""))
        max_tool_calls = st.slider(
            "Sub-Agent Tool Budget",
            min_value=1,
            max_value=20,
            key="max_tool_calls",
        )
        include_tavily = st.toggle(
            "Allow paid Tavily web search",
            key="include_tavily",
        )

        st.divider()
        _render_plugins_sidebar(client)

        st.divider()
        _render_previous_sessions(client, api_url, st.session_state["thread_id"])

        st.divider()
        thread_id = st.text_input("Session Thread ID", key="thread_id")
        col1, col2 = st.columns(2)
        col1.button("New Session", on_click=_reset_session, use_container_width=True)
        if col2.button("Sync Interrupts", use_container_width=True):
            try:
                st.session_state["pending_interrupts"] = client.get_interrupts(thread_id)
                st.session_state["events"] = client.get_events(thread_id)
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

    messages = st.session_state["messages"]
    last_assistant_idx = max(
        (i for i, m in enumerate(messages) if m["role"] == "assistant"),
        default=-1,
    )
    active_title = st.session_state.get("active_session_title")

    for i, msg in enumerate(messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_report_actions(
                    msg["content"],
                    msg_index=i,
                    thread_id=thread_id,
                    session_title=active_title,
                    autonomy_level=autonomy_level,
                    max_tool_calls=max_tool_calls,
                    metadata=(
                        st.session_state.get("last_metadata")
                        if i == last_assistant_idx
                        else None
                    ),
                    events=(
                        st.session_state.get("events", [])
                        if i == last_assistant_idx
                        else None
                    ),
                )

    _render_hitl_panel(client, thread_id)
    _render_event_timeline(st.session_state.get("events", []))
    _render_metadata(st.session_state.get("last_metadata"))

    prompt = st.chat_input(
        "Ask a research question...",
        disabled=bool(st.session_state["pending_interrupts"]),
    )
    if prompt:
        st.session_state["messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        resp = _run_with_live_events(
            client,
            thread_id,
            "Researching...",
            lambda: client.chat(
                message=prompt,
                thread_id=thread_id,
                autonomy_level=autonomy_level,
                max_tool_calls=max_tool_calls,
                include_tavily=include_tavily,
            ),
        )
        if resp is None:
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
