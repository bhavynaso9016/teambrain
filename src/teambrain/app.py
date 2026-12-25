"""ASGI apps for every service and an in-process cluster for tests, the CLI and the eval."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import httpx
from ag_ui.core import RunAgentInput
from ag_ui.encoder import EventEncoder
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.applications import Starlette

from teambrain import __version__
from teambrain.agents.a2a_client import AgentRegistry
from teambrain.agents.a2a_server import a2a_routes, make_card
from teambrain.agents.coordinator import Coordinator
from teambrain.agents.specialists import SpecialistAgent, knowledge_agent, product_agent
from teambrain.agui import run_events
from teambrain.config import Settings
from teambrain.knowledge.product_db import ProductDB
from teambrain.knowledge.store import NoteStore, store_from_settings
from teambrain.llm import LLM, make_llm
from teambrain.mcp_server import build_mcp_server

log = logging.getLogger(__name__)
WEB_DIR = Path(__file__).parent / "web"


def specialist_app(agent: SpecialistAgent, url: str) -> Starlette:
    card = make_card(agent.name, agent.description, url, agent.key, agent.name,
                     ["teambrain", agent.key], agent.examples)
    return Starlette(routes=a2a_routes(card, agent.answer))


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


def coordinator_app(coordinator: Coordinator, url: str) -> FastAPI:
    app = FastAPI(title="TeamBrain coordinator", version=__version__,
                  description="Team assistant: plans with LangGraph, delegates over A2A, streams AG-UI events.")
    card = make_card("TeamBrain Coordinator",
                     "Team assistant that splits a question across the knowledge and product data agents "
                     "and returns one answer with checked citations.",
                     url.rstrip("/") + "/a2a", "team-assistant", "Team assistant", ["teambrain", "coordinator"],
                     ["Why was the radar bracket changed and is the change request approved?"])
    for route in a2a_routes(card, coordinator.answer, rpc_path="/a2a"):
        app.router.routes.append(route)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def index() -> str:
        return (WEB_DIR / "index.html").read_text(encoding="utf-8")

    @app.get("/api/agents")
    async def agents() -> dict[str, Any]:
        catalog = await coordinator.registry.catalog()
        return {"agents": catalog, "unreachable": coordinator.registry.errors}

    @app.post("/api/ask")
    async def ask(body: AskRequest) -> dict[str, Any]:
        try:
            state = await coordinator.ask(body.question)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {key: state.get(key) for key in
                ("question", "answer", "tasks", "planner", "replies", "cited", "unsupported", "grounded",
                 "weak_claims", "claims_checked")}

    @app.post("/agui")
    async def agui(run_input: RunAgentInput) -> StreamingResponse:
        encoder = EventEncoder()

        async def stream():
            async for event in run_events(coordinator, run_input):
                yield encoder.encode(event)

        return StreamingResponse(stream(), media_type=encoder.get_content_type())

    return app


class LocalCluster:
    """All agents in one process. The MCP server runs in-process and the specialists are real A2A
    apps reached through an ASGI transport, so the same protocols are used as in `teambrain serve`."""

    KNOWLEDGE = "http://knowledge.agents.local"
    PRODUCT = "http://product.agents.local"

    def __init__(self, settings: Settings | None = None, llm: LLM | None = None,
                 store: NoteStore | None = None) -> None:
        self.settings = settings or Settings.from_env()
        self.llm = llm or make_llm(self.settings)
        self.store = store or store_from_settings(self.settings)
        self.db = ProductDB(self.settings.product_data)
        self.mcp = build_mcp_server(self.store, self.db)
        self.knowledge = knowledge_agent(self.llm, lambda: self.mcp)
        self.product = product_agent(self.llm, lambda: self.mcp)
        self.apps = {self.KNOWLEDGE: specialist_app(self.knowledge, self.KNOWLEDGE + "/"),
                     self.PRODUCT: specialist_app(self.product, self.PRODUCT + "/")}
        self.http = httpx.AsyncClient(
            mounts={url: httpx.ASGITransport(app=app) for url, app in self.apps.items()}, timeout=120)
        self.registry = AgentRegistry(self.http, list(self.apps))
        self.coordinator = Coordinator(self.registry, self.llm)

    def coordinator_app(self) -> FastAPI:
        return coordinator_app(self.coordinator, "http://coordinator.agents.local")

    async def aclose(self) -> None:
        await self.http.aclose()
        self.db.close()

    async def __aenter__(self) -> LocalCluster:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()
