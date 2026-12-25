"""LLM providers with one small interface: a tool-calling loop, JSON output and free text.

* OfflineLLM - deterministic rules, no API key; used for tests and demos.
* OpenAILLM  - GPT models (default gpt-5.5) through Chat Completions with function calling.
New providers only need to implement the three methods of `LLM`.
"""

from __future__ import annotations

import asyncio
import json
import re
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from teambrain.config import Settings

PN_RE = re.compile(r"\bPN-\d{5}\b", re.IGNORECASE)
CR_RE = re.compile(r"\bCR-\d{4}-\d{3}\b", re.IGNORECASE)


@dataclass
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass
class ToolCallRecord:
    name: str
    arguments: dict[str, Any]
    result: str
    is_error: bool = False


@dataclass
class LLMResult:
    text: str
    tool_calls: list[ToolCallRecord] = field(default_factory=list)


# Executes one tool call and returns (result text, is_error).
ToolExecutor = Callable[[str, dict[str, Any]], Awaitable[tuple[str, bool]]]


class LLMError(RuntimeError):
    """The model could not produce a usable answer."""


class LLM(ABC):
    name = "base"
    offline = False

    @abstractmethod
    async def run_tools(self, system: str, prompt: str, tools: list[ToolSpec], execute: ToolExecutor,
                        max_steps: int = 6) -> LLMResult: ...

    @abstractmethod
    async def complete_json(self, system: str, prompt: str, schema: dict[str, Any]) -> dict[str, Any]: ...

    @abstractmethod
    async def complete(self, system: str, prompt: str) -> str: ...


async def _run_calls(calls: list[tuple[str, dict]], execute: ToolExecutor) -> list[tuple[str, bool]]:
    """Run the tool calls of one model turn concurrently, keeping their order."""
    return list(await asyncio.gather(*(execute(name, args) for name, args in calls)))


# --------------------------------------------------------------------------- OpenAI
class OpenAILLM(LLM):
    name = "openai"

    def __init__(self, model: str = "gpt-5.5", client: Any = None) -> None:
        if client is None:
            import openai

            client = openai.AsyncOpenAI()
        self.client, self.model = client, model

    async def run_tools(self, system, prompt, tools, execute, max_steps=6):
        tool_defs = [{"type": "function", "function": {"name": t.name, "description": t.description,
                                                       "parameters": t.input_schema}} for t in tools]
        messages: list[dict[str, Any]] = [{"role": "system", "content": system},
                                          {"role": "user", "content": prompt}]
        records: list[ToolCallRecord] = []
        for _ in range(max_steps):
            response = await self.client.chat.completions.create(model=self.model, messages=messages,
                                                                 tools=tool_defs)
            choice = response.choices[0]
            msg = choice.message
            if not msg.tool_calls:
                if choice.finish_reason == "length":
                    raise LLMError("The answer was cut off (length limit reached).")
                return LLMResult((msg.content or "").strip(), records)
            messages.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [{"id": tc.id, "type": "function",
                                "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                               for tc in msg.tool_calls],
            })
            parsed: list[tuple[str, dict]] = []
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {"_invalid_json": tc.function.arguments}
                parsed.append((tc.function.name, args if isinstance(args, dict) else {}))
            outputs = await _run_calls(parsed, execute)
            for tc, (name, args), (text, is_error) in zip(msg.tool_calls, parsed, outputs, strict=True):
                records.append(ToolCallRecord(name, args, text, is_error))
                messages.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": f"ERROR: {text}" if is_error else text})
        raise LLMError(f"No final answer after {max_steps} tool steps.")

    async def complete_json(self, system, prompt, schema):
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            response_format={"type": "json_schema",
                             "json_schema": {"name": "result", "schema": schema, "strict": True}},
        )
        try:
            return json.loads(response.choices[0].message.content or "")
        except json.JSONDecodeError as exc:
            raise LLMError("The model did not return valid JSON.") from exc

    async def complete(self, system, prompt):
        response = await self.client.chat.completions.create(
            model=self.model, messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}])
        return (response.choices[0].message.content or "").strip()


# --------------------------------------------------------------------------- Offline
def _first_sentences(text: str, n: int) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", " ".join(text.split()))
    return " ".join(sentences[:n])


def _describe_part(p: dict) -> str:
    line = (f"{p['name']} [part:{p['part_no']}] is {p['release_status']}, owned by {p['owner_team']}, "
            f"supplier {p['supplier']}, material {p['material']}, {p['weight_g']} g, last change "
            f"{p['last_change']}.")
    crs = p.get("change_requests") or []
    if crs:
        line += " Change requests: " + "; ".join(
            f"{c['title']} ({c['status']}) [cr:{c['cr_id']}]" for c in crs) + "."
    return line


def _describe_cr(c: dict) -> str:
    return (f"{c['title']} [cr:{c['cr_id']}] for {c['part_name']} [part:{c['part_no']}] is {c['status']}, "
            f"due {c['due']}. Reason: {c['reason']}.")


class OfflineLLM(LLM):
    """Rule-based stand-in for an LLM. It calls the same MCP tools, so the whole
    A2A/MCP pipeline runs without an API key; answers are templates, not generated text."""

    name = "offline"
    offline = True

    async def run_tools(self, system, prompt, tools, execute, max_steps=6):
        names = {t.name for t in tools}
        records: list[ToolCallRecord] = []

        async def call(name: str, args: dict) -> Any:
            text, is_error = await execute(name, args)
            records.append(ToolCallRecord(name, args, text, is_error))
            return None if is_error else json.loads(text)

        if "search_notes" in names:
            hits = await call("search_notes", {"query": prompt, "limit": 3}) or []
            if not hits:
                return LLMResult("I found no note in the second brain about this.", records)
            top = await call("read_note", {"note_id": hits[0]["id"]})
            text = f'The note "{top["title"]}" ({top["date"]}) says: {_first_sentences(top["body"], 3)} ' \
                   f'[note:{top["id"]}]'
            related = [h for h in hits[1:] if h["score"] >= 0.5 * hits[0]["score"]]
            if related:
                text += "\nRelated notes: " + "; ".join(f'"{h["title"]}" [note:{h["id"]}]' for h in related)
            return LLMResult(text, records)

        if "get_part" in names:
            lines: list[str] = []
            part_nos = list(dict.fromkeys(m.upper() for m in PN_RE.findall(prompt)))[:3]
            cr_ids = list(dict.fromkeys(m.upper() for m in CR_RE.findall(prompt)))[:3]
            for pn in part_nos:
                part = await call("get_part", {"part_no": pn})
                lines.append(_describe_part(part) if part else f"Part {pn} was not found.")
            for cr in cr_ids:
                c = await call("get_change_request", {"cr_id": cr})
                lines.append(_describe_cr(c) if c else f"Change request {cr} was not found.")
            if not part_nos and not cr_ids:
                lower = prompt.lower()
                status = next((s for s in ("open", "approved", "rejected", "in_review")
                               if s.replace("_", " ") in lower), None)
                if "change request" in lower or re.search(r"\bcrs?\b", lower):
                    crs = await call("list_change_requests", {"status": status} if status else {}) or []
                    lines += [_describe_cr(c) for c in crs] or ["No change requests match."]
                else:
                    parts = await call("search_parts", {"query": prompt}) or []
                    lines += [_describe_part(p) for p in parts[:5]] or ["No parts match this question."]
            return LLMResult("\n".join(lines), records)

        return LLMResult("I have no tool that can answer this.", records)

    async def complete_json(self, system, prompt, schema):
        raise LLMError("The offline provider does not generate JSON; use the rule-based planner.")

    async def complete(self, system, prompt):
        raise LLMError("The offline provider does not generate text; use the template synthesizer.")


def make_llm(settings: Settings) -> LLM:
    if settings.provider == "openai":
        return OpenAILLM(settings.openai_model)
    return OfflineLLM()
