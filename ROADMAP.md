# Roadmap

Planned work, roughly in order. Each item is small enough for one pull request and can be opened as a
GitHub issue. Ideas and discussion are welcome in the issues.

## 0.4 - Real note collections
- [ ] **Notes in subfolders** (Obsidian/Logseq-style vaults): note ids from the relative path, citations and
      the `note://` resource with folder-safe ids, sync over the whole tree.
- [ ] **Wiki links** (`[[note]]`): parse links into a graph, `related_notes` MCP tool, and use linked notes
      as extra context for the knowledge agent.
- [ ] **More file types**: plain text and HTML notes; PDFs through an import command that writes Markdown
      into the notes folder (the folder stays the source of truth, ADR 0005).

## 0.5 - Answer quality
- [ ] **Contradiction check**: optional LLM judge (JSON schema output) for sentences that pass the value and
      similarity checks, to catch the "same words, opposite meaning" case the claim check misses today
      (3 of 12 in `evals/claims.json`). Measure cost and the gain with `teambrain eval-claims`.
- [ ] **Bigger eval sets**: more paraphrased queries and negative claims, written by people other than the
      note authors; CI fails when hit@1 or the claim check gets worse than a stored baseline.
- [ ] **Follow-up questions**: keep a short conversation history per AG-UI thread.

## 0.6 - Running it for a team
- [ ] **Persistent A2A tasks** (SQLite task store) so a restart does not lose running tasks.
- [ ] **Authentication**: OAuth 2.1 for the remote MCP server instead of the shared bearer token, and
      authentication between coordinator and agents.
- [ ] **Container image** and a compose file for the four services.

## Done
- 0.3: notes folder as source of truth with lazy, incremental sync; CI, type checks, ADRs.
- 0.2: RAG with local or OpenAI embeddings, FAISS, hybrid search, claim check, retrieval evals.
- 0.1: MCP server, A2A agents, LangGraph coordinator, AG-UI web UI, offline provider.
