"""Provider tool loops tested with a fake SDK client (no network, no API keys)."""

import json
from types import SimpleNamespace as NS

import pytest

from teambrain.config import Settings
from teambrain.llm import LLMError, OfflineLLM, OpenAILLM, ToolSpec, make_llm

TOOLS = [ToolSpec("get_part", "Get a part", {"type": "object", "properties": {"part_no": {"type": "string"}}})]


async def fake_execute(name, args):
    return json.dumps({"part_no": args["part_no"], "name": "Bracket"}), False


class FakeOpenAI:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []
        self.chat = NS(completions=NS(create=self._create))

    async def _create(self, **kwargs):
        self.calls.append(json.loads(json.dumps(kwargs)))
        return self.responses.pop(0)


def openai_turns(arguments='{"part_no": "PN-10021"}'):
    call = NS(id="call_1", function=NS(name="get_part", arguments=arguments))
    first = NS(choices=[NS(finish_reason="tool_calls", message=NS(content=None, tool_calls=[call]))])
    final = NS(choices=[NS(finish_reason="stop", message=NS(content="Bracket [part:PN-10021]", tool_calls=None))])
    return [first, final]


async def test_openai_tool_loop_sends_results_back():
    client = FakeOpenAI(openai_turns())
    result = await OpenAILLM("gpt-5.5", client=client).run_tools("sys", "q", TOOLS, fake_execute)
    assert result.text == "Bracket [part:PN-10021]"
    messages = client.calls[1]["messages"]
    assert messages[2]["tool_calls"][0]["id"] == "call_1"
    assert messages[3] == {"role": "tool", "tool_call_id": "call_1",
                           "content": json.dumps({"part_no": "PN-10021", "name": "Bracket"})}
    assert client.calls[0]["tools"][0]["function"]["name"] == "get_part"


async def test_openai_invalid_json_arguments_do_not_crash():
    seen = []

    async def execute(name, args):
        seen.append(args)
        return "bad arguments", True

    client = FakeOpenAI(openai_turns(arguments="{not json"))
    await OpenAILLM(client=client).run_tools("sys", "q", TOOLS, execute)
    assert seen == [{"_invalid_json": "{not json"}]
    assert client.calls[1]["messages"][3]["content"].startswith("ERROR:")


async def test_openai_json_uses_strict_schema():
    reply = NS(choices=[NS(finish_reason="stop", message=NS(content='{"tasks": []}', tool_calls=None))])
    client = FakeOpenAI([reply])
    assert await OpenAILLM(client=client).complete_json("sys", "q", {"type": "object"}) == {"tasks": []}
    fmt = client.calls[0]["response_format"]
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"] is True


async def test_openai_invalid_json_output_raises():
    reply = NS(choices=[NS(finish_reason="stop", message=NS(content="not json", tool_calls=None))])
    with pytest.raises(LLMError):
        await OpenAILLM(client=FakeOpenAI([reply])).complete_json("sys", "q", {"type": "object"})


async def test_max_steps_limit():
    client = FakeOpenAI(openai_turns()[:1] * 3)
    with pytest.raises(LLMError):
        await OpenAILLM(client=client).run_tools("sys", "q", TOOLS, fake_execute, max_steps=2)


async def test_offline_product_rules_use_ids():
    calls = []

    async def execute(name, args):
        calls.append((name, args))
        if name == "get_part":
            return json.dumps({"part_no": "PN-10021", "name": "Bracket", "release_status": "released",
                               "owner_team": "T", "supplier": "S", "material": "Al", "weight_g": 1,
                               "last_change": "2026-01-01", "change_requests": []}), False
        return "not found", True

    tools = [ToolSpec(n, "", {}) for n in ("get_part", "get_change_request", "search_parts")]
    result = await OfflineLLM().run_tools("sys", "Status of pn-10021 and CR-2026-999?", tools, execute)
    assert calls == [("get_part", {"part_no": "PN-10021"}), ("get_change_request", {"cr_id": "CR-2026-999"})]
    assert "[part:PN-10021]" in result.text and "CR-2026-999 was not found" in result.text


def test_make_llm_and_settings_validation(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")  # dummy, no request is sent
    assert make_llm(Settings(provider="offline")).name == "offline"
    assert make_llm(Settings(provider="openai")).name == "openai"
    with pytest.raises(ValueError):
        Settings(provider="other")
