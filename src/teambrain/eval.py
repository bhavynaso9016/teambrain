"""Evaluations.

* run_eval        - the whole agent system: routing accuracy, source recall, citation grounding, claim check.
                    Run it with --provider offline or openai (and different models) to compare them.
* run_search_eval - retrieval quality of keyword, semantic and hybrid search (hit@1, hit@3, MRR).
* run_claim_eval  - how well the claim check separates supported from invented statements.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from teambrain.app import LocalCluster
from teambrain.config import PROJECT_ROOT, Settings
from teambrain.knowledge.store import NoteStore
from teambrain.llm import LLM

DEFAULT_QUESTIONS = PROJECT_ROOT / "evals" / "questions.json"
DEFAULT_SEARCH_QUESTIONS = PROJECT_ROOT / "evals" / "search_questions.json"
DEFAULT_CLAIMS = PROJECT_ROOT / "evals" / "claims.json"


@dataclass
class CaseResult:
    question: str
    expected_agents: list[str]
    routed_agents: list[str]
    routing_ok: bool
    source_recall: float
    grounded: bool
    latency_ms: int
    claims_checked: int = 0
    weak_claims: int = 0
    error: str | None = None


def load_cases(path: Path) -> list[dict[str, Any]]:
    cases = json.loads(Path(path).read_text(encoding="utf-8"))
    for i, case in enumerate(cases):
        if not case.get("question") or not isinstance(case.get("agents"), list):
            raise ValueError(f"Case {i} needs 'question' and a list of 'agents'")
        case.setdefault("sources", [])
    return cases


async def run_eval(settings: Settings, questions: Path = DEFAULT_QUESTIONS, llm: LLM | None = None
                   ) -> dict[str, Any]:
    cases = load_cases(questions)
    results: list[CaseResult] = []
    async with LocalCluster(settings, llm) as cluster:
        for case in cases:
            started = time.perf_counter()
            try:
                state = await cluster.coordinator.ask(case["question"])
                routed = sorted({t["agent"] for t in state.get("tasks", [])})
                cited = set(state.get("cited", []))
                expected = case["sources"]
                recall = (sum(s in cited for s in expected) / len(expected)) if expected else 1.0
                result = CaseResult(case["question"], sorted(case["agents"]), routed,
                                    routed == sorted(case["agents"]), round(recall, 3),
                                    bool(state.get("grounded")), 0, state.get("claims_checked", 0),
                                    len(state.get("weak_claims", [])))
            except Exception as exc:
                result = CaseResult(case["question"], sorted(case["agents"]), [], False, 0.0, False, 0,
                                    error=f"{type(exc).__name__}: {exc}")
            result.latency_ms = int((time.perf_counter() - started) * 1000)
            results.append(result)
        provider = cluster.llm.name
        search = cluster.store.index_status
    n = len(results) or 1
    summary = {
        "provider": provider,
        "search": search,
        "cases": len(results),
        "routing_accuracy": round(sum(r.routing_ok for r in results) / n, 3),
        "source_recall": round(sum(r.source_recall for r in results) / n, 3),
        "grounded_rate": round(sum(r.grounded for r in results) / n, 3),
        "mean_latency_ms": int(sum(r.latency_ms for r in results) / n),
        "claims_checked": sum(r.claims_checked for r in results),
        "weak_claims": sum(r.weak_claims for r in results),
        "errors": sum(r.error is not None for r in results),
    }
    return {"summary": summary, "results": [asdict(r) for r in results]}


def format_report(report: dict[str, Any]) -> str:
    s = report["summary"]
    lines = [f"Provider: {s['provider']}  search: {s['search']}  cases: {s['cases']}  errors: {s['errors']}",
             f"Routing accuracy {s['routing_accuracy']:.0%} | source recall {s['source_recall']:.0%} | "
             f"grounded {s['grounded_rate']:.0%} | claims checked {s['claims_checked']}, flagged "
             f"{s['weak_claims']} | mean latency {s['mean_latency_ms']} ms", ""]
    for r in report["results"]:
        mark = "ok " if r["routing_ok"] and r["source_recall"] == 1 and r["grounded"] else "!! "
        lines.append(f"{mark}{r['question'][:70]:<70} route={','.join(r['routed_agents']) or '-':<17} "
                     f"recall={r['source_recall']:.2f} grounded={r['grounded']}")
    return "\n".join(lines)


def load_json_list(path: Path, required: tuple[str, ...]) -> list[dict[str, Any]]:
    items = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(items, list):
        raise ValueError(f"{path} must contain a JSON list")
    for i, item in enumerate(items):
        missing = [k for k in required if k not in item]
        if missing:
            raise ValueError(f"Item {i} in {path} misses {', '.join(missing)}")
    return items


def run_search_eval(store: NoteStore, path: Path = DEFAULT_SEARCH_QUESTIONS,
                    modes: tuple[str, ...] = ("keyword", "semantic", "hybrid")) -> dict[str, Any]:
    """Rank of the expected note for each query and mode (top 5)."""
    cases = load_json_list(path, ("query", "note"))
    report: dict[str, Any] = {"search": store.index_status, "cases": len(cases), "modes": {}}
    for mode in modes:
        rows = []
        for case in cases:
            hits = store.search(case["query"], 5, mode)
            used = hits[0]["mode"] if hits else mode
            ids = [h["id"] for h in hits]
            rank = ids.index(case["note"]) + 1 if case["note"] in ids else None
            rows.append({"query": case["query"], "kind": case.get("kind", ""), "expected": case["note"],
                         "rank": rank, "top": ids[:3], "mode_used": used})
        n = len(rows) or 1
        report["modes"][mode] = {
            "hit_at_1": round(sum(r["rank"] == 1 for r in rows) / n, 3),
            "hit_at_3": round(sum(bool(r["rank"] and r["rank"] <= 3) for r in rows) / n, 3),
            "mrr": round(sum(1 / r["rank"] for r in rows if r["rank"]) / n, 3),
            "by_kind": {kind: round(sum(r["rank"] == 1 for r in rows if r["kind"] == kind) /
                                    max(1, sum(r["kind"] == kind for r in rows)), 3)
                        for kind in sorted({r["kind"] for r in rows})},
            "rows": rows,
        }
    return report


def run_claim_eval(store: NoteStore, path: Path = DEFAULT_CLAIMS) -> dict[str, Any]:
    """Treat the claim check as a detector of unsupported statements and measure it."""
    cases = load_json_list(path, ("text", "note_id", "supported"))
    checked = store.check_claims([{"text": c["text"], "note_id": c["note_id"]} for c in cases])
    rows = [{"text": c["text"], "note_id": c["note_id"], "expected_supported": bool(c["supported"]),
             "supported": r["supported"], "similarity": r["similarity"], "reason": r["reason"]}
            for c, r in zip(cases, checked, strict=True)]
    flagged_bad = sum(not r["supported"] and not r["expected_supported"] for r in rows)
    flagged_good = sum(not r["supported"] and r["expected_supported"] for r in rows)
    bad = sum(not r["expected_supported"] for r in rows)
    good = len(rows) - bad
    return {
        "search": store.index_status, "threshold": store.claim_threshold, "cases": len(rows),
        "unsupported_detected": f"{flagged_bad}/{bad}",
        "false_alarms": f"{flagged_good}/{good}",
        "detection_recall": round(flagged_bad / bad, 3) if bad else None,
        "detection_precision": round(flagged_bad / (flagged_bad + flagged_good), 3)
        if flagged_bad + flagged_good else None,
        "rows": rows,
    }


def format_search_report(report: dict[str, Any]) -> str:
    lines = [f"Search eval: {report['cases']} queries, index: {report['search']}", ""]
    for mode, m in report["modes"].items():
        kinds = ", ".join(f"{k or 'all'} {v:.0%}" for k, v in m["by_kind"].items())
        lines.append(f"{mode:<9} hit@1 {m['hit_at_1']:.0%} | hit@3 {m['hit_at_3']:.0%} | MRR {m['mrr']:.2f} | "
                     f"hit@1 by kind: {kinds}")
    return "\n".join(lines)


def format_claim_report(report: dict[str, Any]) -> str:
    lines = [f"Claim check eval: {report['cases']} statements, threshold {report['threshold']}, "
             f"index: {report['search']}",
             f"Unsupported statements flagged: {report['unsupported_detected']} | "
             f"supported statements wrongly flagged: {report['false_alarms']}", ""]
    for r in report["rows"]:
        ok = r["supported"] == r["expected_supported"]
        sim = "-" if r["similarity"] is None else f"{r['similarity']:.2f}"
        lines.append(f"{'ok ' if ok else '!! '}expected={'supported' if r['expected_supported'] else 'invented':<9} "
                     f"sim={sim:<5} {r['text'][:72]}")
    return "\n".join(lines)
