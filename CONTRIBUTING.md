# Contributing

Thanks for taking a look. TeamBrain is a personal project, but issues and pull requests are welcome.

## Set up

```bash
python -m venv .venv && source .venv/bin/activate
make install                 # pip install -e ".[dev]"
pre-commit install           # optional: ruff, mypy and basic file checks before each commit
```

No API key is needed: the default `offline` provider and the fake embedder in the tests cover the whole
system. `teambrain download-model` fetches the local embedding model for the model tests and evals.

## Before you open a pull request

```bash
make check                   # ruff check, mypy, pytest
make eval                    # agent, search and claim check evals (search/claims need the model)
```

- Add or change tests with every behaviour change. Tests live next to the area they cover
  (`tests/test_store.py`, `tests/test_sync.py`, ...); `tests/conftest.py` has the `settings` fixture (a
  private copy of the notes) and `FakeEmbedder`.
- If a change affects retrieval or the claim check, include the `teambrain eval-search` /
  `teambrain eval-claims` numbers before and after in the pull request.
- Larger design changes get a short record in `docs/adr/` (context, decision, consequences).
- Commit messages: imperative mood with a type prefix, e.g. `feat: sync notes deleted outside TeamBrain`,
  `fix: count eval errors`, `docs: ADR for the vector index`.
- Never commit `.env`, API keys, model files (`.models/`) or index files (`.index/`).

## Where things are

See the folder structure in the README. A new MCP tool goes into `mcp_server.py` (with validation errors
raised as `NoteError` / `ProductDataError`) and must be added to the allow-list of the agent that may use it
in `agents/specialists.py`.
