import pytest

from teambrain.agents.coordinator import rule_based_plan
from teambrain.app import LocalCluster
from teambrain.llm import OfflineLLM

BOTH = {"knowledge", "product"}


@pytest.mark.parametrize("question,expected", [
    ("Why did we change the radar bracket material?", ["knowledge"]),
    ("What is the status of PN-10021?", ["product"]),
    ("Which change requests are open?", ["product"]),
    ("How is a part released?", ["knowledge"]),
    ("Why was PN-10021 changed and is CR-2026-031 approved?", ["knowledge", "product"]),
    ("Tell me something", ["knowledge"]),
])
def test_rule_based_plan(question, expected):
    assert [t["agent"] for t in rule_based_plan(question, BOTH)] == expected


def test_rule_based_plan_uses_what_is_available():
    assert [t["agent"] for t in rule_based_plan("Why?", {"product"})] == ["product"]
    assert rule_based_plan("Why?", set()) == []


async def test_mixed_question_uses_both_agents_and_is_grounded(settings):
    events = []

    async def emit(event):
        events.append(event)

    async with LocalCluster(settings) as cluster:
        state = await cluster.coordinator.ask(
            "Why was the radar bracket changed and what is the status of CR-2026-031?", emit=emit)
    assert [t["agent"] for t in state["tasks"]] == ["knowledge", "product"]
    assert state["grounded"] and state["unsupported"] == []
    assert {"note:decision-radar-bracket-material", "cr:CR-2026-031"} <= set(state["cited"])
    types = [e["type"] for e in events]
    assert types[0] == "step_started" and types.count("subagent_started") == 2
    assert "tool_call" in types


class LyingSynthesizer(OfflineLLM):
    """Specialists stay rule-based; the synthesis step adds a citation nobody looked up."""

    offline = False
    name = "lying"

    async def complete_json(self, system, prompt, schema):
        return {"tasks": [{"agent": "knowledge", "question": "radar bracket decision"},
                          {"agent": "product", "question": "status of CR-2026-031"},
                          {"agent": "unknown", "question": "ignored"}]}

    async def complete(self, system, prompt):
        return "Changed for vibration [note:decision-radar-bracket-material], see also [part:PN-99999]."


async def test_unsupported_citations_are_flagged(settings):
    async with LocalCluster(settings, llm=LyingSynthesizer()) as cluster:
        state = await cluster.coordinator.ask("Why was the radar bracket changed and what about CR-2026-031?")
    assert state["planner"] == "lying"
    assert [t["agent"] for t in state["tasks"]] == ["knowledge", "product"]  # unknown agent dropped
    assert state["unsupported"] == ["part:PN-99999"]
    assert state["grounded"] is False


class BrokenPlanner(OfflineLLM):
    offline = False
    name = "broken"

    async def complete_json(self, system, prompt, schema):
        raise RuntimeError("API down")

    async def complete(self, system, prompt):
        raise RuntimeError("API down")


async def test_llm_failures_fall_back_to_rules(settings):
    async with LocalCluster(settings, llm=BrokenPlanner()) as cluster:
        state = await cluster.coordinator.ask("Why was PN-10021 changed and what is its status?")
    assert state["planner"] == "rules (fallback)"
    assert "From the second brain" in state["answer"] and "From the product data" in state["answer"]


async def test_unreachable_agent_gives_partial_answer(settings):
    async with LocalCluster(settings) as cluster:
        await cluster.registry.discover()
        del cluster.registry.agents["product"]
        cluster.registry.base_urls = [cluster.KNOWLEDGE]
        state = await cluster.coordinator.ask("What is the status of PN-10021?")
    # Only the knowledge agent is left, so the rules route the question there.
    assert [t["agent"] for t in state["tasks"]] == ["knowledge"]
    assert state["answer"]


async def test_empty_question_rejected(settings):
    async with LocalCluster(settings) as cluster:
        with pytest.raises(ValueError):
            await cluster.coordinator.ask("   ")
