"""Discover A2A agents from their agent cards and send them tasks."""

from __future__ import annotations

import asyncio
import logging
import time

import httpx
from a2a.client import A2ACardResolver, ClientConfig, create_client
from a2a.helpers import get_data_parts, get_message_text, get_text_parts, new_text_message
from a2a.types import AgentCard, Role, SendMessageRequest, TaskState

from teambrain.agents.common import AgentReply

log = logging.getLogger(__name__)


def _restore_ints(value):
    """A2A data parts are protobuf Values, which store every number as a float."""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, list):
        return [_restore_ints(v) for v in value]
    if isinstance(value, dict):
        return {k: _restore_ints(v) for k, v in value.items()}
    return value


class RemoteAgent:
    def __init__(self, key: str, card: AgentCard, http: httpx.AsyncClient) -> None:
        self.key, self.card, self.http = key, card, http

    def summary(self) -> dict:
        skill = self.card.skills[0] if self.card.skills else None
        return {"id": self.key, "name": self.card.name, "description": self.card.description,
                "url": self.card.supported_interfaces[0].url if self.card.supported_interfaces else "",
                "examples": list(skill.examples) if skill else []}

    async def ask(self, question: str, timeout: float = 120.0) -> AgentReply:
        started = time.perf_counter()
        reply = AgentReply(agent=self.key, question=question, ok=False)
        client = await create_client(agent=self.card,
                                     client_config=ClientConfig(streaming=False, httpx_client=self.http))
        try:
            async with asyncio.timeout(timeout):
                task = None
                async for chunk in client.send_message(
                        SendMessageRequest(message=new_text_message(question, role=Role.ROLE_USER))):
                    if chunk.HasField("task"):
                        task = chunk.task
                    elif chunk.HasField("message"):
                        reply.ok, reply.text = True, get_message_text(chunk.message)
            if task is not None:
                if task.status.state == TaskState.TASK_STATE_COMPLETED:
                    reply.ok = True
                    for artifact in task.artifacts:
                        reply.text += "\n".join(get_text_parts(artifact.parts))
                        for data in get_data_parts(artifact.parts):
                            if isinstance(data, dict):
                                reply.sources += [str(s) for s in data.get("sources", [])]
                                reply.tool_calls += _restore_ints(list(data.get("tool_calls", [])))
                                reply.claims += list(data.get("claims", []) or [])
                else:
                    state = TaskState.Name(task.status.state)
                    detail = get_message_text(task.status.message) if task.status.HasField("message") else ""
                    reply.error = f"{state}: {detail}".strip(": ")
            elif not reply.ok:
                reply.error = "The agent returned no task or message."
        except TimeoutError:
            reply.error = f"No answer within {timeout:.0f} s"
        except Exception as exc:
            log.warning("A2A call to %s failed: %s", self.key, exc)
            reply.error = f"A2A call failed: {exc}"
        finally:
            await client.close()
        reply.latency_ms = int((time.perf_counter() - started) * 1000)
        return reply


class AgentRegistry:
    """Finds agents by reading /.well-known/agent-card.json at each base URL.
    The agent id is the id of the card's first skill (e.g. 'knowledge', 'product')."""

    def __init__(self, http: httpx.AsyncClient, base_urls: list[str]) -> None:
        self.http, self.base_urls = http, base_urls
        self.agents: dict[str, RemoteAgent] = {}
        self.errors: dict[str, str] = {}
        self._lock = asyncio.Lock()

    async def discover(self, force: bool = False) -> dict[str, RemoteAgent]:
        async with self._lock:
            if self.agents and not self.errors and not force:
                return self.agents
            for url in self.base_urls:
                if not force and any(a.summary()["url"].rstrip("/") == url.rstrip("/")
                                     for a in self.agents.values()):
                    continue
                try:
                    card = await A2ACardResolver(httpx_client=self.http, base_url=url).get_agent_card()
                    key = card.skills[0].id if card.skills else card.name
                    self.agents[key] = RemoteAgent(key, card, self.http)
                    self.errors.pop(url, None)
                except Exception as exc:
                    self.errors[url] = str(exc) or type(exc).__name__
                    log.warning("Could not read agent card at %s: %s", url, exc)
            return self.agents

    async def catalog(self) -> list[dict]:
        return [a.summary() for a in (await self.discover()).values()]
