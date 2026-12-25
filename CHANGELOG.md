# Changelog

All notable changes to TeamBrain. The format follows [Keep a Changelog](https://keepachangelog.com/) and the
project uses [semantic versioning](https://semver.org/) (0.x: the API may still change).

## [0.3.1]

### Fixed
- Keep `tokenizers` below 1.0, because version 1 removed functions that the local embeddings use.

## [0.3.0]

### Added
- The notes folder is now the source of truth: notes added, edited or deleted outside TeamBrain are picked
  up without a restart. Search, read and claim checks check the folder at most every
  `TEAMBRAIN_SYNC_INTERVAL` seconds (default 2) and sync only when something changed (ADR 0005).
- Incremental vector index: vectors are stored with a hash of their chunk text and reused; only changed
  chunks are embedded, chunks of deleted notes are removed. Works across restarts with the saved index.
- `teambrain sync` command (`--json`) that updates the saved index and reports embedded, reused and removed
  chunks.
- If embedding fails during a sync, keyword search is still updated and the vector index is marked stale
  until the next successful sync.
- GitHub Actions CI (ruff, mypy, pytest with coverage on Python 3.11 to 3.13, plus a job with the real
  embedding model and the retrieval evals), pre-commit hooks, Makefile.
- Architecture decision records in `docs/adr/`, CONTRIBUTING.md, ROADMAP.md, MIT licence.

### Changed
- The code base passes `mypy` with `check_untyped_defs`; `Optional` values are checked where they were
  assumed before (A2A request message, AG-UI message content, embedder and vector index).
- Changing one note no longer rebuilds the whole vector index.

### Fixed
- `teambrain eval`: when a question raised an error, the error text was stored in `claims_checked`
  (wrong positional argument) and `error` stayed empty, so failed cases were not counted as errors. Found
  by mypy; covered by a test now.
- The in-memory SQLite connection of the product data is closed when a `LocalCluster` closes.

## [0.2.0]

### Added
- Retrieval-augmented generation over the notes: chunking within a token budget, local
  all-MiniLM-L6-v2 embeddings (ONNX Runtime + HF tokenizers) or OpenAI embeddings, FAISS index saved to disk.
- Keyword, semantic and hybrid search modes in the `search_notes` MCP tool, with keyword fallback.
- `check_claims` MCP tool and automatic claim check after each knowledge answer (`weak_claims`).
- `teambrain search`, `eval-search`, `eval-claims` and `download-model` commands.

## [0.1.0]

### Added
- MCP server with note and product data tools, Streamable HTTP and stdio transports, optional bearer token.
- Knowledge and product data agents as A2A servers with agent cards and per-agent tool allow-lists.
- LangGraph coordinator (plan, delegate, synthesize, check) with citation grounding check.
- AG-UI event stream and web UI, OpenAI and offline providers, `teambrain ask/serve/mcp/eval`.
