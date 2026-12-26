from typing import Annotated, NotRequired

from langchain.agents.middleware.types import AgentState


def _merge_dicts(a: dict, b: dict) -> dict:
    """Reducer for delegated_tasks — merges new entries, never overwrites existing ones."""
    return {**a, **b}


def _update_interrupt_map(a: dict, b: dict) -> dict:
    """Reducer for pending_subagent_interrupts — value None deletes an entry."""
    merged = {**a}
    for key, val in b.items():
        if val is None:
            merged.pop(key, None)
        else:
            merged[key] = val
    return merged


class ResearchAgentState(AgentState):
    """
    Extended state schema for the main research orchestrator agent.

    Extra fields (on top of AgentState.messages):

        delegated_tasks — dict[task_id, DelegatedTaskEntry] persisted across turns.
        pending_subagent_interrupts — dict[context_id, SubagentInterruptEntry] when
            an A2A domain sub-agent pauses on its own HITL middleware.
        autonomy_level — supervised | balanced | autonomous
        max_tool_calls — per-sub-agent tool call budget
        include_tavily — whether sub-agents may use paid Tavily tools
        run_id — current run identifier used for Kafka event correlation
    """

    delegated_tasks: NotRequired[Annotated[dict, _merge_dicts]]
    pending_subagent_interrupts: NotRequired[Annotated[dict, _update_interrupt_map]]
    autonomy_level: NotRequired[str]
    max_tool_calls: NotRequired[int]
    include_tavily: NotRequired[bool]
    run_id: NotRequired[str]
