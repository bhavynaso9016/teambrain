import json

from fastapi.testclient import TestClient

from teambrain.app import LocalCluster


def _events(body: str) -> list[dict]:
    return [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]


def _run_input(text: str) -> dict:
    return {"threadId": "t1", "runId": "r1", "state": {}, "tools": [], "context": [], "forwardedProps": {},
            "messages": [{"id": "m1", "role": "user", "content": text}]}


async def test_agui_stream_contains_the_whole_run(settings):
    async with LocalCluster(settings) as cluster:
        with TestClient(cluster.coordinator_app()) as http:
            response = http.post("/agui", json=_run_input("Why was the radar bracket changed and what is the "
                                                          "status of CR-2026-031?"))
    assert response.headers["content-type"].startswith("text/event-stream")
    events = _events(response.text)
    types = [e["type"] for e in events]
    assert types[0] == "RUN_STARTED" and types[-1] == "RUN_FINISHED"
    assert types.count("SUBAGENT_STARTED") == 2 and types.count("SUBAGENT_FINISHED") == 2
    assert {"TOOL_CALL_START", "TOOL_CALL_ARGS", "TOOL_CALL_END", "TOOL_CALL_RESULT"} <= set(types)
    text = "".join(e["delta"] for e in events if e["type"] == "TEXT_MESSAGE_CONTENT")
    assert "[note:decision-radar-bracket-material]" in text
    sources = next(e for e in events if e["type"] == "CUSTOM" and e["name"] == "sources")
    assert sources["value"]["grounded"] is True


async def test_agui_without_user_message_reports_error(settings):
    async with LocalCluster(settings) as cluster:
        with TestClient(cluster.coordinator_app()) as http:
            body = _run_input("x")
            body["messages"] = []
            types = [e["type"] for e in _events(http.post("/agui", json=body).text)]
    assert types == ["RUN_STARTED", "RUN_ERROR"]


async def test_rest_api_and_ui(settings):
    async with LocalCluster(settings) as cluster:
        with TestClient(cluster.coordinator_app()) as http:
            assert "TeamBrain" in http.get("/").text
            agents = http.get("/api/agents").json()
            answer = http.post("/api/ask", json={"question": "Which change requests are open?"}).json()
            too_long = http.post("/api/ask", json={"question": "x" * 2001})
            card = http.get("/.well-known/agent-card.json").json()
    assert {a["id"] for a in agents["agents"]} == {"knowledge", "product"}
    assert answer["grounded"] and "cr:CR-2026-041" in answer["cited"]
    assert too_long.status_code == 422
    assert card["supportedInterfaces"][0]["url"].endswith("/a2a")
