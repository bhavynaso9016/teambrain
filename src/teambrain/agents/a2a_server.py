"""Expose any agent with an `answer(question)` coroutine as an A2A server."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable

from a2a.helpers import get_message_text, new_data_part, new_task_from_user_message, new_text_message, new_text_part
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill, TaskState
from starlette.routing import BaseRoute

from teambrain import __version__
from teambrain.agents.common import AgentAnswer

log = logging.getLogger(__name__)

AnswerFn = Callable[[str], Awaitable[AgentAnswer]]


def make_card(name: str, description: str, url: str, skill_id: str, skill_name: str,
              tags: list[str], examples: list[str]) -> AgentCard:
    return AgentCard(
        name=name,
        description=description,
        version=__version__,
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain", "application/json"],
        capabilities=AgentCapabilities(streaming=False),
        supported_interfaces=[AgentInterface(protocol_binding="JSONRPC", url=url, protocol_version="1.0")],
        skills=[AgentSkill(id=skill_id, name=skill_name, description=description, tags=tags,
                           examples=examples, input_modes=["text/plain"],
                           output_modes=["text/plain", "application/json"])],
    )


class AnswerExecutor(AgentExecutor):
    """Runs one question per A2A task. The result is an artifact with a text part (the answer)
    and a data part (sources and tool calls), so the caller can check citations."""

    def __init__(self, answer: AnswerFn) -> None:
        self._answer = answer

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        message = context.message
        if message is None:  # the request handler always sets it for message/send and message/stream
            raise ValueError("A2A request without a message")
        task = context.current_task
        if task is None:
            task = new_task_from_user_message(message)
            await event_queue.enqueue_event(task)
        updater = TaskUpdater(event_queue=event_queue, task_id=task.id, context_id=task.context_id)
        question = get_message_text(message).strip()
        if not question:
            await updater.failed(message=new_text_message("The message contained no question."))
            return
        await updater.update_status(state=TaskState.TASK_STATE_WORKING)
        try:
            result = await self._answer(question)
        except Exception as exc:
            log.exception("Agent failed")
            await updater.failed(message=new_text_message(f"Agent error: {exc}"))
            return
        await updater.add_artifact(
            parts=[new_text_part(text=result.text, media_type="text/plain"),
                   new_data_part(result.to_data(), media_type="application/json")],
            name="answer",
        )
        await updater.complete()

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        raise NotImplementedError("Cancelling is not supported")


def a2a_routes(card: AgentCard, answer: AnswerFn, rpc_path: str = "/") -> list[BaseRoute]:
    handler = DefaultRequestHandler(agent_executor=AnswerExecutor(answer), task_store=InMemoryTaskStore(),
                                    agent_card=card)
    return [*create_agent_card_routes(card), *create_jsonrpc_routes(handler, rpc_path)]
