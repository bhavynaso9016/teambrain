"""Starts `teambrain serve` on free ports and talks to it over real HTTP:
MCP Streamable HTTP (with token), A2A JSON-RPC between agents and the AG-UI stream."""

import os
import socket
import subprocess
import sys
import time

import httpx
import httpx2
import pytest
from mcp import Client
from mcp.client.streamable_http import streamable_http_client


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def services(settings):
    ports = {name: _free_port() for name in ("mcp", "knowledge", "product", "coordinator")}
    env = {**os.environ, "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost",
           "TEAMBRAIN_NOTES_DIR": str(settings.notes_dir), "TEAMBRAIN_LLM_PROVIDER": "offline",
           "TEAMBRAIN_MCP_TOKEN": "test-token",
           "TEAMBRAIN_MCP_URL": f"http://127.0.0.1:{ports['mcp']}/mcp",
           "TEAMBRAIN_KNOWLEDGE_URL": f"http://127.0.0.1:{ports['knowledge']}",
           "TEAMBRAIN_PRODUCT_URL": f"http://127.0.0.1:{ports['product']}",
           "TEAMBRAIN_COORDINATOR_URL": f"http://127.0.0.1:{ports['coordinator']}"}
    proc = subprocess.Popen([sys.executable, "-m", "teambrain.cli", "serve"], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{ports['coordinator']}"
    try:
        for _ in range(100):
            try:
                if httpx.get(base + "/.well-known/agent-card.json", timeout=1, trust_env=False).status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.1)
        else:
            pytest.fail("services did not start")
        yield ports
    finally:
        proc.terminate()
        proc.wait(timeout=10)


async def test_full_system_over_http(services):
    mcp_url = f"http://127.0.0.1:{services['mcp']}/mcp"
    async with httpx2.AsyncClient(trust_env=False) as anonymous:
        assert (await anonymous.post(mcp_url, json={})).status_code == 401

    # A team member (or a desktop MCP client) adds a note to the remote second brain ...
    authed = httpx2.AsyncClient(headers={"Authorization": "Bearer test-token"}, trust_env=False)
    async with authed, Client(streamable_http_client(mcp_url, http_client=authed)) as mcp:
        added = await mcp.call_tool("add_note", {
            "title": "Decision - seat heating supplier audit",
            "body": "We audit supplier S-17 for the seat heating mat PN-30205 in January 2027."})
        assert not added.is_error

    # ... and the coordinator finds it through the knowledge agent (A2A) and the MCP server.
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{services['coordinator']}", timeout=30,
                                 trust_env=False) as http:
        result = (await http.post("/api/ask", json={"question": "Why do we audit the seat heating supplier?"})).json()
        assert result["grounded"]
        assert any(c.startswith("note:decision-seat-heating-supplier-audit") for c in result["cited"])
        assert all(r["ok"] for r in result["replies"])

        body = {"threadId": "t", "runId": "r", "state": {}, "tools": [], "context": [], "forwardedProps": {},
                "messages": [{"id": "1", "role": "user", "content": "Which change requests are open?"}]}
        async with http.stream("POST", "/agui", json=body) as stream:
            text = "".join([chunk async for chunk in stream.aiter_text()])
        assert '"type":"RUN_FINISHED"' in text and "CR-2026-041" in text
