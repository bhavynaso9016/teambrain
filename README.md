# TeamBrain

[![CI](https://github.com/bhavynaso9016/teambrain/actions/workflows/ci.yml/badge.svg)](https://github.com/bhavynaso9016/teambrain/actions/workflows/ci.yml)
![Python 3.11 to 3.13](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**A multi-agent "second brain" for an engineering team.** A coordinator agent splits a question, sends tasks
to specialist agents over the **Agent2Agent (A2A)** protocol and returns one answer with checked citations.
The specialists read the team's Markdown notes and product data through a **Model Context Protocol (MCP)**
server, which other MCP clients (desktop assistants, IDEs) can use as well. Search is **hybrid RAG**
(keyword + local embeddings in FAISS), every cited statement is **checked against its note**, and the notes
folder stays the source of truth: edit a note in your editor and the next question sees it.

The sample data in `data/` is fictional: the product data management team of a demo vehicle programme
"VX-200".

![Web UI: the coordinator's plan, the A2A tasks, every MCP tool call and the answer with checked citations](docs/screenshot.png)

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
teambrain ask "Why was the radar bracket changed and what is the status of CR-2026-031?"
teambrain serve                                          # then open http://127.0.0.1:8080/
```

This runs with no API key: the `offline` provider uses the same agents, protocols and tools, and only
templates the wording. For a real model set `TEAMBRAIN_LLM_PROVIDER=openai` and `OPENAI_API_KEY` in `.env`
(see `.env.example`; never commit `.env`). For semantic search run `teambrain download-model` once (about
90 MB); without the model TeamBrain uses keyword search.

## What it does

```
 Browser ──AG-UI (SSE)──> Coordinator (LangGraph)  :8080   also an A2A agent at /a2a
                               │  A2A JSON-RPC (agent cards for discovery)
                 ┌─────────────┴──────────────┐
          Knowledge agent :8001        Product data agent :8002
                 │  MCP Streamable HTTP        │
                 └─────────────┬──────────────┘
                       TeamBrain MCP server :8000/mcp  <── other MCP clients (desktop apps, IDEs)
                       notes/*.md (source of truth, synced) + SQLite product data
                       chunks -> embeddings (all-MiniLM-L6-v2 / OpenAI) -> FAISS index (.index/)
```

- **Coordinator** (LangGraph `plan -> delegate -> synthesize -> check`): discovers agents through their A2A
  agent cards, plans with the LLM (JSON schema output, rule fallback), calls agents in parallel, merges the
  answers and checks that every citation (`[note:...]`, `[part:...]`, `[cr:...]`) appeared in a tool result.
- **Specialist agents** (A2A servers): the *knowledge agent* may only use `search_notes` and `read_note`, the
  *product data agent* only the part and change request tools. Each runs an LLM tool-calling loop over its
  allowed MCP tools.
- **MCP server** (`teambrain mcp`): 8 tools (`search_notes`, `read_note`, `add_note`, `check_claims`,
  `get_part`, `search_parts`, `list_change_requests`, `get_change_request`) and a `note://{id}` resource,
  over Streamable HTTP (optional bearer token) or stdio.
- **Hybrid RAG search**: notes are chunked at headings and paragraphs within a token budget (model
  tokenizer); `keyword` (TF-IDF, boost for exact part and change request ids), `semantic` (best chunk per
  note) and `hybrid` (cosine + 0.5 x keyword score, the default). Falls back to keyword search when the
  model or the embeddings API is unavailable, and says so in the result.
- **Live notes folder** (new in 0.3): notes added, edited or deleted outside TeamBrain are picked up without
  a restart. Before a search, read or claim check the server compares file names, sizes and modification
  times at most every `TEAMBRAIN_SYNC_INTERVAL` seconds (default 2). The vector index stores a hash of each
  chunk text, so only changed chunks are embedded again, also after a restart. `teambrain sync` does the
  same from the command line.
- **Claim check (hallucination check)**: after a knowledge answer, every sentence that cites a note is
  checked; it is flagged when it contains numbers, dates or ids missing from the note, or when its best
  similarity to the note's sentences is below 0.6. Flagged sentences come back as `weak_claims`.
- **AG-UI stream** (`POST /agui`): run, step, sub-agent, tool call and text events as Server-Sent Events,
  shown live in the web UI.
- **Evaluations**: `teambrain eval` (routing accuracy, source recall, grounding, latency on 10 questions),
  `teambrain eval-search` (hit@1, hit@3, MRR per search mode on 20 queries) and `teambrain eval-claims`
  (flagged invented vs. correct statements).

## Design decisions

The main trade-offs are written down as short decision records in [`docs/adr/`](docs/adr/README.md): why
agents talk A2A while data goes through one MCP server, why there is an offline provider, why embeddings run
on ONNX Runtime without PyTorch, why an exact FAISS index instead of a vector database, how the notes folder
is synced (lazy and incremental rather than a watcher thread) and why the claim check flags instead of
blocking.

## Usage

```bash
teambrain ask "..." [--provider openai] [--json]       # one question, all agents in one process
teambrain serve [--only mcp|knowledge|product|coordinator]
teambrain mcp --transport stdio                         # for desktop MCP clients
teambrain search "a plug came off the cable bundle" --mode semantic
teambrain sync [--json]                                 # update the saved index after editing notes
teambrain eval | eval-search | eval-claims [--out report.json]
```

Desktop MCP client entry (stdio):

```json
{"mcpServers": {"teambrain": {"command": "teambrain", "args": ["mcp", "--transport", "stdio"],
  "env": {"TEAMBRAIN_NOTES_DIR": "/path/to/your/notes"}}}}
```

Coordinator endpoints: `GET /api/agents`, `POST /api/ask`, `POST /agui`, `GET /docs` (OpenAPI),
`GET /.well-known/agent-card.json`. All settings are environment variables, listed in `.env.example`.

## Tech stack

Python 3.11+, LangGraph, OpenAI SDK (function calling, JSON schema output, embeddings), A2A Python SDK 1.x,
MCP Python SDK 2.x, AG-UI protocol, FastAPI/Starlette, uvicorn, httpx, ONNX Runtime, Hugging Face
`tokenizers` and `huggingface_hub`, FAISS, scikit-learn, NumPy, SQLite. Tooling: pytest, pytest-cov, ruff,
mypy, pre-commit, GitHub Actions. The web UI is plain HTML and JavaScript.

## Project structure

```
src/teambrain/
  config.py                  settings from environment variables
  knowledge/store.py         notes, sync, keyword/semantic/hybrid search, add note, claim check
  knowledge/vector_index.py  FAISS index with per-chunk hashes, incremental build, saved to disk
  knowledge/chunking.py      token-limited chunks
  knowledge/embeddings.py    all-MiniLM-L6-v2 (HF tokenizers + ONNX Runtime) and OpenAI embeddings
  knowledge/product_db.py    parts and change requests (SQLite)
  mcp_server.py              MCP tools and resource, HTTP app with optional bearer token
  llm.py, prompts.py         OpenAI and offline providers, system prompts, plan JSON schema
  agents/                    specialists, A2A server/client, LangGraph coordinator
  agui.py, app.py            AG-UI stream, ASGI apps, in-process cluster
  eval.py, cli.py            evaluations and command line
  web/index.html             web UI
data/                        fictional notes and product data
evals/                       agent, search and claim check eval sets
docs/adr/                    architecture decision records
tests/                       pytest suite
```

## Development and testing

```bash
make check        # ruff check + mypy + pytest
make cov          # tests with coverage
make eval         # all three evaluations
```

- **109 tests** (106 run anywhere; 3 need the downloaded model and are skipped without it), branch coverage
  86%. They cover chunking, both embedders, the incremental FAISS index (reuse, removal, saved index,
  other model, broken metadata), sync and auto-sync throttling (with an injected clock), every search mode
  and the keyword fallback, the claim check, every MCP tool in process and over HTTP, the OpenAI tool loop
  with a fake client, A2A discovery and calls, the AG-UI stream, the REST API, the CLI and the evaluations.
  `tests/test_integration_servers.py` starts `teambrain serve` on free ports and checks the whole system
  over real HTTP.
- `ruff check` and `mypy` (with `check_untyped_defs`) pass; CI runs them with the tests on Python 3.11,
  3.12 and 3.13, and a second job runs the model tests and retrieval evals with the real model.

Results with the local model:

| Evaluation | Result |
| --- | --- |
| Search, 20 queries, hit@1 | keyword 75%, semantic 95%, hybrid 100% |
| Search, 12 paraphrased queries, hit@1 | keyword 58%, semantic 100%, hybrid 100% |
| Claim check, 12 invented statements | 9 flagged (3 by values, 6 by similarity) |
| Claim check, 12 correct statements | 0 flagged by mistake |
| Agents, 10 questions (offline provider) | routing 100%, source recall 100%, grounded 100% |

The hybrid weight (0.5) and the claim threshold (0.6) were chosen on these same small fictional sets, so
treat the numbers as a sanity check, not a benchmark.

**Not covered by automated tests:** live OpenAI calls (chat and embeddings are tested with fake clients that
check the request format). The offline provider templates its answers, so they read less fluently than an
LLM's.

## Limitations

- The MCP bearer token is a shared secret, not OAuth, and the A2A agents have no authentication: run them in
  a trusted network.
- The claim check misses statements that reuse the note's words but say the opposite (3 of 12 in the eval).
- One process owns the FAISS index, and a store-wide lock serialises searches with syncs; fine for a team,
  not for many concurrent users.
- A2A tasks are kept in memory; a restart forgets them.

Planned work is in [ROADMAP.md](ROADMAP.md), changes per version in [CHANGELOG.md](CHANGELOG.md).

## License

MIT, see [LICENSE](LICENSE).
