# 0001 - Agents talk A2A, data access goes through one MCP server

**Status:** accepted (0.1)

## Context
Questions mix two kinds of knowledge: free-text team notes and structured product data. One agent with all
tools tends to call the wrong tools, and the team also wants to use the same knowledge from desktop
assistants and IDEs, not only from TeamBrain.

## Decision
- One **MCP server** owns all data access (notes, claim check, parts, change requests). Any MCP client can
  use it over Streamable HTTP or stdio.
- Two **specialist agents** (knowledge, product data) each get an allow-list of MCP tools and run as
  **A2A** servers with agent cards. The **coordinator** discovers them through their cards, plans, calls
  them in parallel and merges the answers.
- `LocalCluster` runs the same apps in one process (ASGI transport, in-process MCP), so tests use the real
  protocols without opening ports.

## Consequences
- Least privilege per agent, and the data layer is reusable outside TeamBrain.
- More moving parts: four services in `teambrain serve`, two network hops per question. Fine for a team
  tool, but latency matters more than in a single-agent design.
- A2A has no authentication here yet; the agents must run in a trusted network (see ROADMAP).
