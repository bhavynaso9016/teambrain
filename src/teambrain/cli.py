"""Command line: ask, search, sync, serve, mcp, eval, eval-search, eval-claims, download-model."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from urllib.parse import urlparse

from teambrain.config import PROJECT_ROOT, Settings, load_dotenv


def _quiet_logs() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    for name in ("httpx", "a2a", "mcp", "uvicorn.access"):
        logging.getLogger(name).setLevel(logging.WARNING)


def _port(url: str, default: int) -> int:
    return urlparse(url).port or default


def _settings(args: argparse.Namespace) -> Settings:
    settings = Settings.from_env()
    if getattr(args, "provider", None):
        settings.provider = args.provider
        settings.__post_init__()
    return settings


def _mcp_target(settings: Settings):
    """Specialists in `serve` mode talk to the MCP server over Streamable HTTP."""
    if not settings.mcp_token:
        return lambda: settings.mcp_url
    import httpx2
    from mcp.client.streamable_http import streamable_http_client

    shared = httpx2.AsyncClient(headers={"Authorization": f"Bearer {settings.mcp_token}"},
                                timeout=httpx2.Timeout(30.0, read=300.0))
    return lambda: streamable_http_client(settings.mcp_url, http_client=shared)


async def _serve(settings: Settings, host: str, only: str | None) -> None:
    import httpx
    import uvicorn

    from teambrain.agents.a2a_client import AgentRegistry
    from teambrain.agents.coordinator import Coordinator
    from teambrain.agents.specialists import knowledge_agent, product_agent
    from teambrain.app import coordinator_app, specialist_app
    from teambrain.llm import make_llm
    from teambrain.mcp_server import build_http_app, from_settings

    llm = make_llm(settings)
    target = _mcp_target(settings)
    services = {
        "mcp": (lambda: build_http_app(from_settings(settings), settings.mcp_token), _port(settings.mcp_url, 8000)),
        "knowledge": (lambda: specialist_app(knowledge_agent(llm, target), settings.knowledge_url.rstrip("/") + "/"),
                      _port(settings.knowledge_url, 8001)),
        "product": (lambda: specialist_app(product_agent(llm, target), settings.product_url.rstrip("/") + "/"),
                    _port(settings.product_url, 8002)),
    }
    http = httpx.AsyncClient(timeout=180)
    registry = AgentRegistry(http, [settings.knowledge_url, settings.product_url])
    services["coordinator"] = (lambda: coordinator_app(Coordinator(registry, llm), settings.coordinator_url),
                               _port(settings.coordinator_url, 8080))
    selected = [only] if only else list(services)
    servers = []
    for name in selected:
        factory, port = services[name]
        config = uvicorn.Config(factory(), host=host, port=port, log_level="warning")
        servers.append(uvicorn.Server(config))
        print(f"{name:<12} http://{host}:{port}", flush=True)
    print(f"LLM provider: {llm.name}. Open http://{host}:{services['coordinator'][1]}/ for the web UI."
          if "coordinator" in selected else f"LLM provider: {llm.name}", flush=True)
    if "mcp" in selected:
        print("Notes auto-sync: " + (f"checks {settings.notes_dir} every {settings.sync_interval:g} s"
                                     if settings.sync_interval is not None else "off"), flush=True)
    try:
        await asyncio.gather(*(s.serve() for s in servers))
    finally:
        await http.aclose()


async def _ask(settings: Settings, question: str, as_json: bool) -> int:
    from teambrain.app import LocalCluster

    async with LocalCluster(settings) as cluster:
        state = await cluster.coordinator.ask(question)
    if as_json:
        print(json.dumps({k: state.get(k) for k in ("question", "tasks", "planner", "answer", "cited",
                                                     "unsupported", "grounded", "weak_claims",
                                                     "claims_checked")}, indent=2))
        return 0
    print(f"Plan ({state['planner']}): " + ", ".join(t["agent"] for t in state.get("tasks", [])))
    print()
    print(state["answer"])
    print()
    print("Citations checked: " + ("all found in tool results" if state.get("grounded")
                                   else "NOT found: " + ", ".join(state.get("unsupported", []))))
    weak = state.get("weak_claims", [])
    if state.get("claims_checked"):
        print(f"Statements checked against their notes: {state['claims_checked']}, flagged: {len(weak)}")
    for claim in weak:
        print(f"  ! {claim['text']} [note:{claim['note_id']}] - {claim['reason']}")
    return 0


def _search(settings: Settings, query: str, mode: str | None, limit: int, as_json: bool) -> int:
    from teambrain.knowledge.store import store_from_settings

    store = store_from_settings(settings)
    hits = store.search(query, limit, mode)
    if as_json:
        print(json.dumps(hits, indent=2))
        return 0
    print(f"Index: {store.index_status}")
    for hit in hits:
        print(f"{hit['score']:>7.3f}  {hit['id']}  ({hit['mode']})\n         {hit['snippet']}")
    return 0


def _sync(settings: Settings, as_json: bool) -> int:
    """Bring the saved vector index up to date with the notes folder (embeds only changed chunks)."""
    from teambrain.knowledge.store import store_from_settings

    settings.sync_interval = None  # one explicit sync, no auto-sync
    report = store_from_settings(settings).last_sync
    # A fresh process has no earlier note list, so only the vector index (saved on disk) can say what changed.
    summary = {"notes_dir": str(settings.notes_dir), "notes": report.notes,
               "index_dir": str(settings.index_dir) if settings.index_dir else None,
               "index": report.to_dict()["index"], "error": report.error}
    if as_json:
        print(json.dumps(summary, indent=2))
        return 0 if report.error is None else 1
    print(f"Notes:        {report.notes} in {settings.notes_dir}")
    print(f"Vector index: {report.index or 'off (keyword search only)'}"
          + (f" in {settings.index_dir}" if report.index and settings.index_dir else ""))
    if report.error:
        print(f"Error: {report.error}", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    load_dotenv(Path.cwd() / ".env")
    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(prog="teambrain", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_ask = sub.add_parser("ask", help="Ask a question (all agents in one process)")
    p_ask.add_argument("question")
    p_ask.add_argument("--provider", choices=["offline", "openai"])
    p_ask.add_argument("--json", action="store_true", help="Print the full result as JSON")

    p_search = sub.add_parser("search", help="Search the notes (keyword, semantic or hybrid)")
    p_search.add_argument("query")
    p_search.add_argument("--mode", choices=["hybrid", "semantic", "keyword"])
    p_search.add_argument("--limit", type=int, default=5)
    p_search.add_argument("--json", action="store_true")

    p_sync = sub.add_parser("sync", help="Update the saved search index after notes changed outside TeamBrain")
    p_sync.add_argument("--json", action="store_true")

    p_serve = sub.add_parser("serve", help="Run MCP server, agents and coordinator as HTTP services")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--only", choices=["mcp", "knowledge", "product", "coordinator"])
    p_serve.add_argument("--provider", choices=["offline", "openai"])

    p_mcp = sub.add_parser("mcp", help="Run only the MCP server (stdio for desktop clients, or http)")
    p_mcp.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    p_mcp.add_argument("--port", type=int, default=8000)

    p_eval = sub.add_parser("eval", help="Run the evaluation question set")
    p_eval.add_argument("--provider", choices=["offline", "openai"])
    p_eval.add_argument("--questions", type=Path)
    p_eval.add_argument("--out", type=Path, help="Write the full report as JSON")

    p_es = sub.add_parser("eval-search", help="Compare keyword, semantic and hybrid search")
    p_es.add_argument("--questions", type=Path)
    p_es.add_argument("--out", type=Path)

    p_ec = sub.add_parser("eval-claims", help="Measure the claim check on labelled statements")
    p_ec.add_argument("--claims", type=Path)
    p_ec.add_argument("--out", type=Path)

    p_dl = sub.add_parser("download-model", help="Download the local embedding model from the Hugging Face Hub")
    p_dl.add_argument("--dir", type=Path, help="Target folder (default: TEAMBRAIN_EMBED_MODEL_DIR)")

    args = parser.parse_args(argv)
    _quiet_logs()
    try:
        if args.command == "ask":
            return asyncio.run(_ask(_settings(args), args.question, args.json))
        if args.command == "search":
            return _search(_settings(args), args.query, args.mode, args.limit, args.json)
        if args.command == "sync":
            return _sync(_settings(args), args.json)
        if args.command in ("eval-search", "eval-claims"):
            from teambrain import eval as ev
            from teambrain.knowledge.store import store_from_settings

            store = store_from_settings(_settings(args))
            if args.command == "eval-search":
                report = ev.run_search_eval(store, args.questions or ev.DEFAULT_SEARCH_QUESTIONS)
                print(ev.format_search_report(report))
            else:
                report = ev.run_claim_eval(store, args.claims or ev.DEFAULT_CLAIMS)
                print(ev.format_claim_report(report))
            if args.out:
                args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
            return 0
        if args.command == "download-model":
            from teambrain.knowledge.embeddings import HF_REPO, download_model

            target = download_model(args.dir or _settings(args).embed_model_dir)
            print(f"{HF_REPO} saved to {target}")
            return 0
        if args.command == "serve":
            asyncio.run(_serve(_settings(args), args.host, args.only))
            return 0
        if args.command == "mcp":
            from teambrain.mcp_server import main as mcp_main

            mcp_main(args.transport, port=args.port)
            return 0
        if args.command == "eval":
            from teambrain.eval import DEFAULT_QUESTIONS, format_report, run_eval

            report = asyncio.run(run_eval(_settings(args), args.questions or DEFAULT_QUESTIONS))
            print(format_report(report))
            if args.out:
                args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
            return 0
    except (ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    return 1


if __name__ == "__main__":
    sys.exit(main())
