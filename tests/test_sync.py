"""Notes changed outside TeamBrain: sync, incremental vector index, auto-sync throttling."""

import json
import logging

import pytest
from mcp import Client

from teambrain.cli import main
from teambrain.config import Settings
from teambrain.knowledge.product_db import ProductDB
from teambrain.knowledge.store import NoteError, NoteStore
from teambrain.knowledge.vector_index import VectorIndex
from teambrain.mcp_server import build_mcp_server

NEW_NOTE = "---\ntitle: Brake caliper bracket\ntags: [brakes]\n---\nThe brake caliper bracket keeps its cast iron.\n"


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def store(settings, fake_embedder):
    return NoteStore(settings.notes_dir, embedder=fake_embedder, index_dir=settings.index_dir)


def test_initial_sync_reports_every_note_as_added(store):
    report = store.last_sync
    assert report.added == sorted(store.notes) and not report.changed and not report.deleted
    assert report.index is not None and report.index.status == "built"
    assert report.index.embedded == report.index.chunks == len(store.vectors)


def test_sync_finds_a_note_added_outside(settings, fake_embedder, store):
    calls = len(fake_embedder.calls)
    (settings.notes_dir / "brake-caliper.md").write_text(NEW_NOTE, encoding="utf-8")
    report = store.sync()
    assert report.added == ["brake-caliper"] and not report.changed and not report.deleted
    assert report.index.status == "updated" and report.index.embedded == 1
    assert len(fake_embedder.calls) == calls + 1  # one batch with only the new chunk
    for mode in ("keyword", "semantic", "hybrid"):
        assert store.search("brake caliper cast iron", 1, mode)[0]["id"] == "brake-caliper"


def test_sync_reembeds_only_the_edited_note(settings, store):
    path = settings.notes_dir / "glossary-pdm-terms.md"
    path.write_text(path.read_text(encoding="utf-8") + "\nBOM - bill of materials, the parts list of a module.\n",
                    encoding="utf-8")
    report = store.sync()
    assert report.changed == ["glossary-pdm-terms"] and not report.added
    note_chunks = [c for c in store.vectors.chunks if c.note_id == "glossary-pdm-terms"]
    assert report.index.embedded <= len(note_chunks)
    assert report.index.reused == report.index.chunks - report.index.embedded
    assert "bill of materials" in store.get("glossary-pdm-terms").body


def test_sync_removes_a_deleted_note_everywhere(settings, store):
    (settings.notes_dir / "lessons-learned-camera-harness.md").unlink()
    report = store.sync()
    assert report.deleted == ["lessons-learned-camera-harness"] and report.index.removed >= 1
    assert all(c.note_id != "lessons-learned-camera-harness" for c in store.vectors.chunks)
    for mode in ("keyword", "semantic", "hybrid"):
        ids = [h["id"] for h in store.search("camera harness connector strain relief", 5, mode)]
        assert "lessons-learned-camera-harness" not in ids
    with pytest.raises(NoteError, match="not found"):
        store.get("lessons-learned-camera-harness")


def test_claim_check_uses_the_edited_text(settings, store):
    claim = [{"text": "The radar bracket is made of titanium.", "note_id": "decision-radar-bracket-material"}]
    assert store.check_claims(claim)[0]["supported"] is False
    path = settings.notes_dir / "decision-radar-bracket-material.md"
    path.write_text("---\ntitle: Radar bracket material\n---\nThe radar bracket is made of titanium.\n",
                    encoding="utf-8")
    store.sync()
    assert store.check_claims(claim)[0]["supported"] is True  # cached passages of the old text are gone


def test_unchanged_folder_reports_no_changes(fake_embedder, store):
    calls = len(fake_embedder.calls)
    report = store.sync()
    assert not report.has_changes and report.index.status == "loaded"
    assert len(fake_embedder.calls) == calls


def test_identical_chunk_texts_are_embedded_once(settings, fake_embedder):
    (settings.notes_dir / "copy-a.md").write_text(NEW_NOTE, encoding="utf-8")
    (settings.notes_dir / "copy-b.md").write_text(NEW_NOTE, encoding="utf-8")
    store = NoteStore(settings.notes_dir, embedder=fake_embedder)
    report = store.last_sync.index
    assert report.chunks == len(store.vectors) and report.embedded == report.chunks - 1


def test_auto_sync_is_throttled(settings, fake_embedder):
    clock = FakeClock()
    store = NoteStore(settings.notes_dir, embedder=fake_embedder, sync_interval=5, clock=clock)
    (settings.notes_dir / "brake-caliper.md").write_text(NEW_NOTE, encoding="utf-8")
    assert all(h["id"] != "brake-caliper" for h in store.search("brake caliper", 3, "keyword"))  # too early
    clock.now += 5
    assert store.search("brake caliper", 1, "keyword")[0]["id"] == "brake-caliper"
    assert store.last_sync.added == ["brake-caliper"]
    clock.now += 5
    assert store.maybe_sync() is None  # nothing changed since


def test_auto_sync_off_by_default(settings, store):
    (settings.notes_dir / "brake-caliper.md").write_text(NEW_NOTE, encoding="utf-8")
    assert store.maybe_sync() is None
    with pytest.raises(NoteError):
        store.get("brake-caliper")


def test_note_added_through_teambrain_does_not_trigger_a_sync(settings, fake_embedder):
    store = NoteStore(settings.notes_dir, embedder=fake_embedder, sync_interval=0)
    note = store.add("Brake caliper bracket", "The brake caliper bracket keeps its cast iron.")
    assert store.maybe_sync() is None
    assert store.search("brake caliper", 1)[0]["id"] == note.id


def test_failed_embedding_keeps_keyword_search_current(settings, fake_embedder, store, caplog):
    fake_embedder.fail = True
    (settings.notes_dir / "brake-caliper.md").write_text(NEW_NOTE, encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        report = store.sync()
    assert report.error and "embedding service down" in report.error
    assert store.index_status.startswith("stale")
    assert store.search("brake caliper", 1, "keyword")[0]["id"] == "brake-caliper"
    fake_embedder.fail = False
    retry = store.sync()  # the next sync catches up
    assert retry.error is None and retry.index.embedded == 1
    assert store.search("brake caliper cast iron", 1, "semantic")[0]["id"] == "brake-caliper"


def test_saved_index_of_another_model_is_not_used(settings, fake_embedder, store):
    class OtherModel(type(fake_embedder)):
        name = "fake:other"

    other = OtherModel()
    fresh = NoteStore(settings.notes_dir, embedder=other, index_dir=settings.index_dir)
    assert fresh.last_sync.index.status == "built" and fresh.last_sync.index.reused == 0


def test_broken_index_metadata_is_rebuilt(settings, fake_embedder, store, caplog):
    meta = next(settings.index_dir.glob("*.json"))
    meta.write_text("{not json", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        again = NoteStore(settings.notes_dir, embedder=fake_embedder, index_dir=settings.index_dir)
    assert again.last_sync.index.status == "built"
    assert "Saved vector index ignored" in caplog.text


def test_empty_folder_removes_the_saved_index(settings, fake_embedder, store):
    for path in settings.notes_dir.glob("*.md"):
        path.unlink()
    report = store.sync()
    assert report.notes == 0 and len(store.vectors) == 0
    assert not list(settings.index_dir.glob("*.faiss"))
    assert store.search("anything", 3, "hybrid") == []


def test_vector_index_without_folder_keeps_everything_in_memory(fake_embedder, store):
    index = VectorIndex(fake_embedder)
    report = index.build(store.vectors.chunks)
    assert report.status == "built" and len(index) == len(store.vectors)
    assert str(index.build(store.vectors.chunks)).startswith("loaded")


async def test_mcp_search_sees_notes_added_outside(settings, fake_embedder):
    store = NoteStore(settings.notes_dir, embedder=fake_embedder, sync_interval=0)
    mcp = build_mcp_server(store, ProductDB(settings.product_data))
    (settings.notes_dir / "brake-caliper.md").write_text(NEW_NOTE, encoding="utf-8")
    async with Client(mcp) as client:
        hits = (await client.call_tool("search_notes", {"query": "brake caliper cast iron"})).structured_content
        note = await client.call_tool("read_note", {"note_id": "brake-caliper"})
    assert hits["result"][0]["id"] == "brake-caliper"
    assert "cast iron" in note.content[0].text


def test_cli_sync(settings, monkeypatch, capsys):
    monkeypatch.setenv("TEAMBRAIN_NOTES_DIR", str(settings.notes_dir))
    monkeypatch.setenv("TEAMBRAIN_INDEX_DIR", str(settings.index_dir))
    assert main(["sync", "--json"]) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["notes"] == len(list(settings.notes_dir.glob("*.md"))) and first["index"] is None  # embeddings off
    (settings.notes_dir / "brake-caliper.md").write_text(NEW_NOTE, encoding="utf-8")
    assert main(["sync"]) == 0
    out = capsys.readouterr().out
    assert "off (keyword search only)" in out and str(settings.notes_dir) in out


@pytest.mark.parametrize(("value", "expected"), [("off", None), ("", None), ("0", 0.0), ("2.5", 2.5)])
def test_sync_interval_setting(monkeypatch, value, expected):
    monkeypatch.setenv("TEAMBRAIN_SYNC_INTERVAL", value)
    assert Settings.from_env().sync_interval == expected


def test_sync_interval_must_be_a_number(monkeypatch):
    monkeypatch.setenv("TEAMBRAIN_SYNC_INTERVAL", "soon")
    with pytest.raises(ValueError, match="number of seconds"):
        Settings.from_env()
    with pytest.raises(ValueError, match="0 or more"):
        Settings(sync_interval=-1)
