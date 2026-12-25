"""AG-UI (Agent-User Interaction protocol) endpoint: streams the coordinator's work as events."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

from ag_ui.core import (
    CustomEvent,
    RunAgentInput,
    RunErrorEvent,
    RunFinishedEvent,
    RunStartedEvent,
    StepFinishedEvent,
    StepStartedEvent,
    SubagentErrorEvent,
    SubagentFinishedEvent,
    SubagentStartedEvent,
    TextMessageContentEvent,
    TextMessageEndEvent,
    TextMessageStartEvent,
    ToolCallArgsEvent,
    ToolCallEndEvent,
    ToolCallResultEvent,
    ToolCallStartEvent,
)
from ag_ui.core.events import BaseEvent, RunFinishedSuccessOutcome, SubagentFinishedSuccessOutcome

from teambrain.agents.coordinator import Coordinator


def last_user_text(run_input: RunAgentInput) -> str:
    for message in reversed(run_input.messages):
        if getattr(message, "role", None) == "user":
            content = message.content
            if isinstance(content, str):
                return content
            if not isinstance(content, list):
                return ""
            return " ".join(getattr(part, "text", "") for part in content if getattr(part, "text", None))
    return ""


def to_agui(event: dict[str, Any]) -> list[BaseEvent]:
    kind = event["type"]
    if kind == "step_started":
        return [StepStartedEvent(step_name=event["step"])]
    if kind == "step_finished":
        out: list[BaseEvent] = [StepFinishedEvent(step_name=event["step"])]
        if event["step"] == "plan":
            out.append(CustomEvent(name="plan", value={"tasks": event["tasks"], "planner": event["planner"]}))
        return out
    if kind == "subagent_started":
        return [SubagentStartedEvent(subagent_run_id=event["run_id"], name=event["agent"],
                                     description=event["question"])]
    if kind == "tool_call":
        call_id = str(uuid.uuid4())
        run_id = event["run_id"]
        return [
            ToolCallStartEvent(tool_call_id=call_id, tool_call_name=event["name"], subagent_run_id=run_id),
            ToolCallArgsEvent(tool_call_id=call_id, delta=json.dumps(event.get("arguments", {})),
                              subagent_run_id=run_id),
            ToolCallEndEvent(tool_call_id=call_id, subagent_run_id=run_id),
            ToolCallResultEvent(message_id=str(uuid.uuid4()), tool_call_id=call_id, role="tool",
                                content=event.get("result", ""), subagent_run_id=run_id),
        ]
    if kind == "subagent_finished":
        if event["ok"]:
            return [SubagentFinishedEvent(subagent_run_id=event["run_id"],
                                          outcome=SubagentFinishedSuccessOutcome(),
                                          result={"latency_ms": event["latency_ms"]})]
        return [SubagentErrorEvent(subagent_run_id=event["run_id"], message=event.get("error") or "failed")]
    return []


async def run_events(coordinator: Coordinator, run_input: RunAgentInput) -> AsyncIterator[BaseEvent]:
    thread_id, run_id = run_input.thread_id, run_input.run_id
    yield RunStartedEvent(thread_id=thread_id, run_id=run_id)
    question = last_user_text(run_input).strip()
    if not question:
        yield RunErrorEvent(message="No user message with a question was sent.", code="empty_question")
        return

    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

    async def emit(event: dict[str, Any]) -> None:
        await queue.put(event)

    async def work() -> Any:
        try:
            return await coordinator.ask(question, emit=emit)
        finally:
            await queue.put(None)

    job = asyncio.create_task(work())
    while (event := await queue.get()) is not None:
        for out in to_agui(event):
            yield out
    try:
        state = await job
    except Exception as exc:
        yield RunErrorEvent(message=f"The coordinator failed: {exc}", code="coordinator_error")
        return

    message_id = str(uuid.uuid4())
    answer = state["answer"]
    yield TextMessageStartEvent(message_id=message_id, role="assistant")
    for i in range(0, len(answer), 120):
        yield TextMessageContentEvent(message_id=message_id, delta=answer[i:i + 120])
    yield TextMessageEndEvent(message_id=message_id)
    yield CustomEvent(name="sources", value={"cited": state.get("cited", []), "grounded": state.get("grounded"),
                                             "unsupported": state.get("unsupported", []),
                                             "weak_claims": state.get("weak_claims", []),
                                             "claims_checked": state.get("claims_checked", 0)})
    yield RunFinishedEvent(thread_id=thread_id, run_id=run_id, outcome=RunFinishedSuccessOutcome(),
                           result={"grounded": state.get("grounded"), "planner": state.get("planner")})
