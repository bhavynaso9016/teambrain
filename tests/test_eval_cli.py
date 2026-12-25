import json

from teambrain.cli import main
from teambrain.eval import DEFAULT_QUESTIONS, format_report, load_cases, run_eval


async def test_offline_eval(settings):
    report = await run_eval(settings, DEFAULT_QUESTIONS)
    summary = report["summary"]
    assert summary["cases"] == len(load_cases(DEFAULT_QUESTIONS)) and summary["errors"] == 0
    assert summary["routing_accuracy"] == 1.0 and summary["grounded_rate"] == 1.0
    assert summary["source_recall"] == 1.0
    assert "Routing accuracy 100%" in format_report(report)


def test_cli_ask_json(settings, monkeypatch, capsys):
    monkeypatch.setenv("TEAMBRAIN_NOTES_DIR", str(settings.notes_dir))
    assert main(["ask", "What is the status of PN-10021?", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["tasks"][0]["agent"] == "product" and out["grounded"] is True


def test_cli_rejects_empty_question(settings, monkeypatch, capsys):
    monkeypatch.setenv("TEAMBRAIN_NOTES_DIR", str(settings.notes_dir))
    assert main(["ask", "  "]) == 2
    assert "must not be empty" in capsys.readouterr().err


async def test_eval_records_errors_per_case(settings, monkeypatch):
    from teambrain.agents.coordinator import Coordinator

    async def broken(self, question, emit=None):
        raise RuntimeError("agent unreachable")

    monkeypatch.setattr(Coordinator, "ask", broken)
    report = await run_eval(settings, DEFAULT_QUESTIONS)
    first = report["results"][0]
    assert first["error"] == "RuntimeError: agent unreachable"
    assert first["claims_checked"] == 0 and first["routing_ok"] is False
    assert report["summary"]["errors"] == report["summary"]["cases"]
