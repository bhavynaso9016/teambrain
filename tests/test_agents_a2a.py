import httpx
from a2a.client import A2ACardResolver
from starlette.applications import Starlette

from teambrain.agents.a2a_client import AgentRegistry, RemoteAgent
from teambrain.agents.a2a_server import a2a_routes, make_card
from teambrain.app import LocalCluster


async def test_agent_cards_are_discoverable(settings):
    async with LocalCluster(settings) as cluster:
        catalog = await cluster.registry.catalog()
        raw = await cluster.http.get(cluster.KNOWLEDGE + "/.well-known/agent-card.json")
    assert {a["id"] for a in catalog} == {"knowledge", "product"}
    card = raw.json()
    assert card["supportedInterfaces"][0]["protocolBinding"] == "JSONRPC"
    assert card["skills"][0]["id"] == "knowledge"


async def test_knowledge_agent_over_a2a_cites_notes(settings):
    async with LocalCluster(settings) as cluster:
        agents = await cluster.registry.discover()
        reply = await agents["knowledge"].ask("What did we learn from the camera harness problem?")
    assert reply.ok, reply.error
    assert "[note:lessons-learned-camera-harness]" in reply.text
    assert "note:lessons-learned-camera-harness" in reply.sources
    assert [c["name"] for c in reply.tool_calls] == ["search_notes", "read_note", "check_claims"]
    assert reply.claims and all(c["supported"] for c in reply.claims)
    assert reply.tool_calls[0]["arguments"]["limit"] == 3  # ints survive the protobuf round trip


async def test_product_agent_over_a2a(settings):
    async with LocalCluster(settings) as cluster:
        reply = await (await cluster.registry.discover())["product"].ask("What is the status of PN-20118?")
    assert reply.ok
    assert "draft" in reply.text and "[cr:CR-2026-041]" in reply.text
    assert {"part:PN-20118", "cr:CR-2026-041"} <= set(reply.sources)


async def _broken(question):
    raise RuntimeError("database offline")


async def test_failing_agent_returns_failed_task():
    url = "http://broken.local"
    card = make_card("Broken", "Always fails", url + "/", "broken", "Broken", ["test"], [])
    app = Starlette(routes=a2a_routes(card, _broken))
    async with httpx.AsyncClient(mounts={url: httpx.ASGITransport(app=app)}) as http:
        resolved = await A2ACardResolver(httpx_client=http, base_url=url).get_agent_card()
        reply = await RemoteAgent("broken", resolved, http).ask("anything")
    assert not reply.ok
    assert "FAILED" in reply.error and "database offline" in reply.error


async def test_registry_reports_unreachable_agents():
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(503))) as http:
        registry = AgentRegistry(http, ["http://down.local"])
        assert await registry.discover() == {}
    assert "http://down.local" in registry.errors
