---
title: How the team agents are connected
date: 2026-12-01
tags: [architecture, agents, a2a, mcp]
author: PDM team
---
The team assistant is a coordinator agent. It reads the agent cards of the specialist agents and sends them tasks over the Agent2Agent (A2A) protocol.

The knowledge agent answers from this second brain. The product data agent answers questions about parts, release states and change requests. Both agents use the same MCP server, which offers tools such as search_notes, read_note, add_note, get_part and list_change_requests.

Every answer must cite its sources, for example a note id or a part number, so that people can check it.
