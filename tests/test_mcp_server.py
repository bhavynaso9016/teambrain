from mcp import Client
from starlette.testclient import TestClient

from teambrain.mcp_server import build_http_app, from_settings

EXPECTED_TOOLS = {"search_notes", "read_note", "add_note", "get_part", "search_parts",
                  "list_change_requests", "get_change_request", "check_claims"}


async def test_tools_are_listed_with_schemas(settings):
    async with Client(from_settings(settings)) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    assert set(tools) == EXPECTED_TOOLS
    status = tools["list_change_requests"].input_schema["properties"]["status"]
    assert {"open", "approved"} <= set(status["anyOf"][0]["enum"])


async def test_search_read_and_add_note(settings):
    async with Client(from_settings(settings)) as client:
        hits = (await client.call_tool("search_notes", {"query": "camera harness connector"})).structured_content
        top = hits["result"][0]["id"]
        note = await client.call_tool("read_note", {"note_id": top})
        assert "strain relief" in note.content[0].text
        added = await client.call_tool("add_note", {"title": "Test note about brakes",
                                                    "body": "Brake caliper bracket keeps its material."})
        assert not added.is_error
        again = await client.call_tool("search_notes", {"query": "brake caliper"})
        assert again.structured_content["result"][0]["title"] == "Test note about brakes"


async def test_tool_errors_reach_the_client(settings):
    async with Client(from_settings(settings)) as client:
        bad_part = await client.call_tool("get_part", {"part_no": "X-1"})
        bad_status = await client.call_tool("list_change_requests", {"status": "done"})
        missing = await client.call_tool("read_note", {"note_id": "missing"})
    assert bad_part.is_error and "PN-12345" in bad_part.content[0].text
    assert bad_status.is_error
    assert missing.is_error and "not found" in missing.content[0].text


async def test_note_resource(settings):
    async with Client(from_settings(settings)) as client:
        result = await client.read_resource("note://glossary-pdm-terms")
    assert "Effectivity" in result.contents[0].text


def test_http_endpoint_requires_token_when_configured(settings):
    app = build_http_app(from_settings(settings), token="secret")
    with TestClient(app) as http:
        assert http.post("/mcp", json={}).status_code == 401
        assert http.post("/mcp", json={}, headers={"Authorization": "Bearer wrong"}).status_code == 401
        ok = http.post("/mcp", json={}, headers={"Authorization": "Bearer secret"})
        assert ok.status_code != 401
