"""LangGraph StateGraph agent loop for BEEBO.

Graph flow:
    START -> agent --(tool calls)--> tools --(local result)--> agent -> ... -> END
                                           --(BODY action)---> END

When a tool requires BODY hardware (e.g. `capture_image` on camera or `run_command` on
Raspberry Pi), the `tools` node returns `requested_action` + `action_args` so BRAIN can
ask BODY to execute it and send back the result.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any, TypedDict

from google.genai import types
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.graph import END, StateGraph

from brain.skills.actions import ActionContext
from brain.skills.loader import SkillSet

logger = logging.getLogger(__name__)

ModelInvoker = Callable[[list[Any], types.GenerateContentConfig], Awaitable[Any]]


class AgentState(TypedDict):
    contents: list[Any]
    lc_messages: list[BaseMessage]
    pending_calls: list[dict[str, Any]]
    steps: int
    max_steps: int
    reply: str | None
    requested_action: str | None
    action_args: dict[str, Any]


def build_agent_graph(
    invoke_model: ModelInvoker,
    config: types.GenerateContentConfig,
    skills: SkillSet,
    ctx: ActionContext,
) -> Any:
    """Compile a LangGraph StateGraph for one agentic chat turn."""

    async def agent_node(state: AgentState) -> dict[str, Any]:
        step = state["steps"] + 1
        logger.debug("[AGENT] step %d/%d: calling model", step, state["max_steps"])
        response = await invoke_model(state["contents"], config)
        raw_calls = list(getattr(response, "function_calls", None) or [])

        if not raw_calls:
            text = (getattr(response, "text", None) or "").strip()
            logger.debug("[AGENT] step %d: final reply=%r", step, text)
            lc = [*state["lc_messages"], AIMessage(content=text)]
            return {
                "steps": step,
                "lc_messages": lc,
                "pending_calls": [],
                "reply": text or None,
            }

        calls = [
            {"name": call.name, "args": dict(call.args or {})}
            for call in raw_calls
        ]
        logger.debug("[AGENT] step %d: model requested tools=%s", step, calls)
        candidates = getattr(response, "candidates", None) or []
        next_contents = list(state["contents"])
        if candidates and getattr(candidates[0], "content", None) is not None:
            next_contents.append(candidates[0].content)

        lc = [
            *state["lc_messages"],
            AIMessage(
                content="",
                tool_calls=[
                    {"id": f"call_{step}_{i}", "name": c["name"], "args": c["args"]}
                    for i, c in enumerate(calls)
                ],
            ),
        ]
        return {
            "contents": next_contents,
            "lc_messages": lc,
            "pending_calls": calls,
            "steps": step,
        }

    async def tools_node(state: AgentState) -> dict[str, Any]:
        result_parts: list[types.Part] = []
        lc = list(state["lc_messages"])

        for i, call in enumerate(state["pending_calls"]):
            name = str(call["name"])
            args = dict(call.get("args") or {})
            outcome = skills.run(name, args, ctx)
            logger.info("[SKILL] model used '%s'(%s) -> %s", name, args, outcome.result)
            lc.append(
                ToolMessage(
                    content=outcome.result,
                    tool_call_id=f"call_{state['steps']}_{i}",
                    name=name,
                )
            )
            if outcome.requested_action:
                logger.debug(
                    "[AGENT] pausing for BODY action '%s' args=%s",
                    outcome.requested_action,
                    outcome.action_args,
                )
                return {
                    "lc_messages": lc,
                    "pending_calls": [],
                    "requested_action": outcome.requested_action,
                    "action_args": dict(outcome.action_args),
                }
            result_parts.append(
                types.Part.from_function_response(name=name, response={"result": outcome.result})
            )

        next_contents = [
            *state["contents"],
            types.Content(role="user", parts=result_parts),
        ]
        return {
            "contents": next_contents,
            "lc_messages": lc,
            "pending_calls": [],
        }

    def route_after_agent(state: AgentState) -> str:
        if state["pending_calls"] and state["steps"] < state["max_steps"]:
            return "tools"
        return END

    def route_after_tools(state: AgentState) -> str:
        if state["requested_action"] or state["steps"] >= state["max_steps"]:
            return END
        return "agent"

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)
    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", route_after_agent, {"tools": "tools", END: END})
    graph.add_conditional_edges("tools", route_after_tools, {"agent": "agent", END: END})
    return graph.compile()


class BeeboAgent:
    """Runs the compiled LangGraph agent loop for one user turn."""

    def __init__(self, max_steps: int = 4) -> None:
        self._max_steps = max_steps

    async def run(
        self,
        prompt: str,
        invoke_model: ModelInvoker,
        config: types.GenerateContentConfig,
        skills: SkillSet,
        ctx: ActionContext,
    ) -> dict[str, Any]:
        compiled = build_agent_graph(invoke_model, config, skills, ctx)
        initial: AgentState = {
            "contents": [types.Content(role="user", parts=[types.Part(text=prompt)])],
            "lc_messages": [HumanMessage(content=prompt)],
            "pending_calls": [],
            "steps": 0,
            "max_steps": self._max_steps,
            "reply": None,
            "requested_action": None,
            "action_args": {},
        }
        return dict(await compiled.ainvoke(initial))
