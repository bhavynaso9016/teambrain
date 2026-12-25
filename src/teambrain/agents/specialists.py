"""Specialist agents: an LLM tool loop over a filtered set of MCP tools."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Any

from mcp import Client

from teambrain import prompts
from teambrain.agents.common import AgentAnswer, extract_claims
from teambrain.llm import LLM, ToolSpec

log = logging.getLogger(__name__)

# Returns what mcp.Client accepts: an in-process MCPServer, a URL or a transport.
McpTarget = Callable[[], Any]


def _tool_data(result: Any) -> Any:
    structured = getattr(result, "structured_content", None)
    if isinstance(structured, dict):
        return structured.get("result", structured)
    text = "".join(getattr(c, "text", "") for c in result.content)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def extract_sources(tool: str, data: Any) -> set[str]:
    """Source ids that a tool result proves exist (used for the citation check)."""
    items = data if isinstance(data, list) else [data]
    found: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        if tool in ("search_notes", "read_note", "add_note") and "id" in item:
            found.add(f"note:{item['id']}")
        if "part_no" in item:
            found.add(f"part:{item['part_no']}")
        if "cr_id" in item:
            found.add(f"cr:{item['cr_id']}")
        for cr in item.get("change_requests", []) or []:
            found.add(f"cr:{cr['cr_id']}")
    return found


class SpecialistAgent:
    def __init__(self, key: str, name: str, description: str, system_prompt: str,
                 allowed_tools: list[str], llm: LLM, mcp_target: McpTarget,
                 examples: list[str] | None = None) -> None:
        self.key, self.name, self.description = key, name, description
        self.system_prompt, self.allowed_tools = system_prompt, list(allowed_tools)
        self.llm, self.mcp_target, self.examples = llm, mcp_target, examples or []

    async def answer(self, question: str) -> AgentAnswer:
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty")
        sources: set[str] = set()
        async with Client(self.mcp_target()) as mcp:
            listed = await mcp.list_tools()
            tools = [ToolSpec(t.name, t.description or "", t.input_schema)
                     for t in listed.tools if t.name in self.allowed_tools]

            async def execute(name: str, args: dict[str, Any]) -> tuple[str, bool]:
                if name not in self.allowed_tools:
                    return f"Tool '{name}' is not available to the {self.key} agent.", True
                try:
                    result = await mcp.call_tool(name, args)
                except Exception as exc:  # transport problems become a tool error the model can read
                    log.warning("MCP call %s failed: %s", name, exc)
                    return f"Tool call failed: {exc}", True
                if result.is_error:
                    return "".join(getattr(c, "text", "") for c in result.content), True
                data = _tool_data(result)
                sources.update(extract_sources(name, data))
                return json.dumps(data, ensure_ascii=False), False

            result = await self.llm.run_tools(self.system_prompt, question, tools, execute)
            calls = [{"name": c.name, "arguments": c.arguments, "is_error": c.is_error,
                      "result": c.result[:1500]} for c in result.tool_calls]
            claims: list[dict[str, Any]] = []
            if "check_claims" in {t.name for t in listed.tools}:
                claims = await self._check_claims(mcp, result.text, calls)
        return AgentAnswer(result.text, sorted(sources), calls, claims)

    async def _check_claims(self, mcp: Client, text: str, calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Hallucination check after the answer is written: every statement that cites a note is checked
        against that note on the MCP server. Runs in code, not as a model decision, so it cannot be skipped."""
        statements = extract_claims(text)
        pairs = [{"text": s["text"], "note_id": n} for s in statements for n in s["note_ids"]]
        if not pairs:
            return []
        try:
            result = await mcp.call_tool("check_claims", {"claims": pairs})
        except Exception as exc:
            log.warning("Claim check failed: %s", exc)
            return []
        data = _tool_data(result)
        calls.append({"name": "check_claims", "arguments": {"claims": len(pairs)}, "is_error": result.is_error,
                      "result": json.dumps(data, ensure_ascii=False)[:1500]})
        if result.is_error or not isinstance(data, list):
            return []
        # A statement that cites several notes is supported if one of them supports it.
        merged: dict[str, dict[str, Any]] = {}
        for item in data:
            best = merged.get(item["text"])
            if best is None or (item["supported"], item["similarity"] or 0) > (best["supported"],
                                                                                best["similarity"] or 0):
                merged[item["text"]] = item
        return list(merged.values())


def knowledge_agent(llm: LLM, mcp_target: McpTarget) -> SpecialistAgent:
    return SpecialistAgent(
        key="knowledge",
        name="TeamBrain Knowledge Agent",
        description="Answers from the team's second brain: decisions, how-tos, meeting notes and lessons "
                    "learned. Cites note ids.",
        system_prompt=prompts.KNOWLEDGE_AGENT,
        allowed_tools=["search_notes", "read_note"],
        llm=llm, mcp_target=mcp_target,
        examples=["Why did we change the radar bracket material?", "How is a part released?"],
    )


def product_agent(llm: LLM, mcp_target: McpTarget) -> SpecialistAgent:
    return SpecialistAgent(
        key="product",
        name="TeamBrain Product Data Agent",
        description="Answers questions about parts, release states, suppliers and change requests from "
                    "the product data. Cites part numbers and change request ids.",
        system_prompt=prompts.PRODUCT_AGENT,
        allowed_tools=["get_part", "search_parts", "list_change_requests", "get_change_request"],
        llm=llm, mcp_target=mcp_target,
        examples=["What is the status of PN-10021?", "Which change requests are open?"],
    )
