# 0002 - A rule-based offline LLM provider that uses the same protocols

**Status:** accepted (0.1)

## Context
Tests and evaluations must run without an API key, without cost and with the same result every time.
Mocking the whole agent layer would skip exactly the parts most likely to break: tool calls, A2A messages,
citation checks.

## Decision
`OfflineLLM` implements the three methods of the `LLM` interface (tool loop, JSON output, text) with rules
and templates. It calls the same MCP tools over the same A2A and MCP paths as the OpenAI provider; only the
wording of the answer is templated.

## Consequences
- The whole system runs in CI and on a laptop with no key; evals compare providers on the same question set.
- Offline answers are less fluent, and routing rules can hide planning mistakes a real model would make, so
  `teambrain eval --provider openai` is still needed before trusting a prompt change.
- The OpenAI provider is tested with a fake client that checks the request format, not with live calls.
