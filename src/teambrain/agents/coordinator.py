"""Coordinator agent: a LangGraph workflow that plans, delegates over A2A and checks citations.

plan -> delegate -> synthesize -> check
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from collections.abc import Awaitable, Callable
from typing import Any, TypedDict, cast

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from teambrain import prompts
from teambrain.agents.a2a_client import AgentRegistry
from teambrain.agents.common import AgentAnswer, AgentReply, citations_in
from teambrain.llm import LLM, LLMError

log = logging.getLogger(__name__)

Emit = Callable[[dict[str, Any]], Awaitable[None]]

PRODUCT_HINTS = re.compile(
    r"\bPN-\d{5}\b|\bCR-\d{4}-\d{3}\b|change requests?|\bcrs?\b|release (status|state)|\breleased\b|"
    r"\bstatus\b|supplier|weight|which parts|part numbers?|in review|\bdraft\b|obsolete",
    re.IGNORECASE)
KNOWLEDGE_HINTS = re.compile(
    r"\bwhy\b|decid|decision|lesson|how (do|does|is|are|to)|process|meeting|\bnotes?\b|onboard|glossary|"
    r"\bmean(s|ing)?\b|root cause|explain|background|what happened|convention|second brain",
    re.IGNORECASE)
HOW_TO = re.compile(r"^\s*(how|what does|what is meant)\b", re.IGNORECASE)
IDS = re.compile(r"\bPN-\d{5}\b|\bCR-\d{4}-\d{3}\b", re.IGNORECASE)
AGENT_LABELS = {"knowledge": "From the second brain", "product": "From the product data"}


class CoordinatorState(TypedDict, total=False):
    question: str
    tasks: list[dict[str, str]]
    planner: str
    replies: list[dict[str, Any]]
    answer: str
    sources: list[str]
    cited: list[str]
    unsupported: list[str]
    grounded: bool
    weak_claims: list[dict[str, Any]]
    claims_checked: int


def rule_based_plan(question: str, available: set[str]) -> list[dict[str, str]]:
    wants_product = bool(PRODUCT_HINTS.search(question))
    if HOW_TO.match(question) and not IDS.search(question):
        wants_product = False  # "How is a part released?" is a process question, not a data lookup
    wants_knowledge = bool(KNOWLEDGE_HINTS.search(question)) or not wants_product
    tasks = []
    if wants_knowledge and "knowledge" in available:
        tasks.append({"agent": "knowledge", "question": question})
    if wants_product and "product" in available:
        tasks.append({"agent": "product", "question": question})
    if not tasks and available:
        tasks.append({"agent": sorted(available)[0], "question": question})
    return tasks


async def _no_emit(_: dict[str, Any]) -> None:
    return None


def _emit(config: RunnableConfig) -> Emit:
    return (config.get("configurable") or {}).get("emit") or _no_emit


class Coordinator:
    def __init__(self, registry: AgentRegistry, llm: LLM, agent_timeout: float = 120.0) -> None:
        self.registry, self.llm, self.agent_timeout = registry, llm, agent_timeout
        graph = StateGraph(CoordinatorState)
        graph.add_node("plan", self._plan)
        graph.add_node("delegate", self._delegate)
        graph.add_node("synthesize", self._synthesize)
        graph.add_node("check", self._check)
        graph.add_edge(START, "plan")
        graph.add_conditional_edges("plan", lambda s: "delegate" if s.get("tasks") else "synthesize")
        graph.add_edge("delegate", "synthesize")
        graph.add_edge("synthesize", "check")
        graph.add_edge("check", END)
        self.graph = graph.compile()

    async def ask(self, question: str, emit: Emit | None = None) -> CoordinatorState:
        question = (question or "").strip()
        if not question:
            raise ValueError("Question must not be empty")
        if len(question) > 2000:
            raise ValueError("Question is too long (max 2,000 characters)")
        state = await self.graph.ainvoke({"question": question}, config={"configurable": {"emit": emit}})
        return cast(CoordinatorState, state)

    async def answer(self, question: str) -> AgentAnswer:
        """Used when the coordinator itself is called over A2A."""
        state = await self.ask(question)
        return AgentAnswer(state["answer"], state.get("cited", []), [])

    # ----------------------------------------------------------------- nodes
    async def _plan(self, state: CoordinatorState, config: RunnableConfig) -> CoordinatorState:
        emit = _emit(config)
        await emit({"type": "step_started", "step": "plan"})
        agents = await self.registry.discover()
        available = set(agents)
        tasks, planner = [], "rules"
        if not self.llm.offline and available:
            catalog = [a.summary() for a in agents.values()]
            prompt = (f"Agent catalog:\n{json.dumps(catalog, indent=2)}\n\n"
                      f"User question:\n{state['question']}")
            try:
                raw = await self.llm.complete_json(prompts.PLANNER, prompt, prompts.PLAN_SCHEMA)
                seen = set()
                for t in raw.get("tasks", []):
                    agent, q = str(t.get("agent", "")), str(t.get("question", "")).strip()
                    if agent in available and q and agent not in seen:
                        tasks.append({"agent": agent, "question": q[:2000]})
                        seen.add(agent)
                planner = self.llm.name
            except (LLMError, Exception) as exc:  # any provider error falls back to the rules
                log.warning("LLM planning failed, using rules: %s", exc)
                planner = "rules (fallback)"
        if not tasks:
            tasks = rule_based_plan(state["question"], available)
            planner = planner if planner != self.llm.name else "rules (fallback)"
        await emit({"type": "step_finished", "step": "plan", "tasks": tasks, "planner": planner})
        return {"tasks": tasks, "planner": planner}

    async def _delegate(self, state: CoordinatorState, config: RunnableConfig) -> CoordinatorState:
        emit = _emit(config)
        await emit({"type": "step_started", "step": "delegate"})
        agents = await self.registry.discover()

        async def run(task: dict[str, str]) -> AgentReply:
            run_id = str(uuid.uuid4())
            await emit({"type": "subagent_started", "agent": task["agent"], "run_id": run_id,
                        "question": task["question"]})
            agent = agents.get(task["agent"])
            if agent is None:
                reply = AgentReply(agent=task["agent"], question=task["question"], ok=False,
                                   error="Agent is not reachable")
            else:
                reply = await agent.ask(task["question"], timeout=self.agent_timeout)
            for call in reply.tool_calls:
                await emit({"type": "tool_call", "agent": reply.agent, "run_id": run_id, **call})
            await emit({"type": "subagent_finished", "agent": reply.agent, "run_id": run_id, "ok": reply.ok,
                        "error": reply.error, "latency_ms": reply.latency_ms})
            return reply

        replies = await asyncio.gather(*(run(t) for t in state["tasks"]))
        await emit({"type": "step_finished", "step": "delegate"})
        return {"replies": [r.to_dict() for r in replies]}

    async def _synthesize(self, state: CoordinatorState, config: RunnableConfig) -> CoordinatorState:
        emit = _emit(config)
        await emit({"type": "step_started", "step": "synthesize"})
        replies = state.get("replies", [])
        ok = [r for r in replies if r["ok"] and r["text"].strip()]
        failed = [r for r in replies if not r["ok"]]
        failure_note = "".join(f"\n\nThe {r['agent']} agent could not answer: {r['error']}" for r in failed)
        if not replies:
            answer = "No agent is available to answer this question right now."
        elif not ok:
            answer = "None of the agents could answer." + failure_note
        elif len(ok) == 1:
            answer = ok[0]["text"].strip() + failure_note
        elif self.llm.offline:
            answer = self._template(ok) + failure_note
        else:
            prompt = f"Question: {state['question']}\n\n" + "\n\n".join(
                f"Answer from the {r['agent']} agent:\n{r['text']}" for r in ok) + failure_note
            try:
                answer = await self.llm.complete(prompts.SYNTHESIZER, prompt)
            except Exception as exc:
                log.warning("Synthesis failed, using template: %s", exc)
                answer = self._template(ok) + failure_note
        await emit({"type": "step_finished", "step": "synthesize"})
        return {"answer": answer}

    @staticmethod
    def _template(ok: list[dict[str, Any]]) -> str:
        return "\n\n".join(f"{AGENT_LABELS.get(r['agent'], r['agent'])}:\n{r['text'].strip()}" for r in ok)

    async def _check(self, state: CoordinatorState, config: RunnableConfig) -> CoordinatorState:
        """Every citation in the final answer must come from a tool result of a specialist (grounded), and
        statements flagged by the specialists' claim check are reported for review (weak_claims)."""
        emit = _emit(config)
        await emit({"type": "step_started", "step": "check"})
        sources = sorted({s for r in state.get("replies", []) for s in r.get("sources", [])})
        cited = citations_in(state.get("answer", ""))
        unsupported = [c for c in cited if c not in sources]
        claims = [c for r in state.get("replies", []) for c in r.get("claims", [])]
        weak = [{"text": c["text"], "note_id": c["note_id"], "similarity": c.get("similarity"),
                 "reason": c.get("reason", "")} for c in claims if not c.get("supported")]
        await emit({"type": "step_finished", "step": "check", "unsupported": unsupported, "weak_claims": weak,
                    "claims_checked": len(claims)})
        return {"sources": sources, "cited": cited, "unsupported": unsupported, "grounded": not unsupported,
                "weak_claims": weak, "claims_checked": len(claims)}
