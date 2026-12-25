import pytest
from mcp import Client

from teambrain.knowledge.product_db import ProductDB
from teambrain.knowledge.store import NoteError, NoteStore
from teambrain.mcp_server import build_mcp_server


@pytest.fixture
def store(settings, fake_embedder):
    return NoteStore(settings.notes_dir, embedder=fake_embedder, index_dir=settings.index_dir)


def test_index_is_saved_and_reused(settings, fake_embedder, store):
    assert store.index_status.startswith("built")
    calls_after_build = len(fake_embedder.calls)
    again = NoteStore(settings.notes_dir, embedder=fake_embedder, index_dir=settings.index_dir)
    assert again.index_status.startswith("loaded")
    assert len(fake_embedder.calls) == calls_after_build  # nothing embedded again
    (settings.notes_dir / "glossary-pdm-terms.md").write_text("---\ntitle: Glossary\n---\nChanged text.\n")
    changed = NoteStore(settings.notes_dir, embedder=fake_embedder, index_dir=settings.index_dir)
    # Only the changed note's chunk is embedded; the saved vectors of the other notes are reused.
    assert changed.index_status.startswith("updated")
    assert changed.last_sync.index is not None and changed.last_sync.index.embedded == 1
    assert fake_embedder.calls[-1] == 1


@pytest.mark.parametrize("mode", ["semantic", "hybrid", "keyword"])
def test_every_mode_finds_the_radar_decision(store, mode):
    hits = store.search("radar bracket material vibration", 3, mode)
    assert hits[0]["id"] == "decision-radar-bracket-material"
    assert all(h["mode"] == mode for h in hits)


def test_default_mode_is_hybrid_with_embeddings_and_keyword_without(settings, store):
    assert store.search("strain relief")[0]["mode"] == "hybrid"
    plain = NoteStore(settings.notes_dir)
    assert plain.search("strain relief")[0]["mode"] == "keyword"
    assert plain.search("strain relief", mode="semantic")[0]["mode"] == "keyword"


def test_semantic_snippet_is_the_best_matching_passage(settings, fake_embedder):
    small = NoteStore(settings.notes_dir, embedder=fake_embedder, chunk_tokens=40)
    assert len(small.vectors) > len(small.notes)  # notes were split into several chunks
    hit = small.search("burst pressure coolant hose", 1, "semantic")[0]
    assert hit["id"] == "meeting-2026-11-05-pdm-sync"
    assert "hose" in hit["snippet"]


def test_new_note_is_embedded_alone_and_found(store, fake_embedder):
    fake_embedder.calls.clear()
    note = store.add("Seat heater supplier audit", "The seat heater supplier passed the audit in December.",
                     ["interior"])
    assert sum(fake_embedder.calls) == 1  # only the new note's chunk was embedded
    assert store.search("seat heater audit", 1, "semantic")[0]["id"] == note.id


def test_embedding_failure_falls_back_to_keyword(store, fake_embedder):
    fake_embedder.fail = True
    hits = store.search("strain relief", 2, "hybrid")
    assert hits and hits[0]["mode"] == "keyword"


def test_invalid_mode_and_query(store):
    with pytest.raises(NoteError, match="Unknown search mode"):
        store.search("radar", mode="fuzzy")
    with pytest.raises(NoteError, match="too long"):
        store.search("x" * 2001)


def test_claim_check_flags_invented_values_and_unrelated_statements(store):
    results = store.check_claims([
        {"text": "The connector came loose because the harness had no strain relief at the exit.",
         "note_id": "lessons-learned-camera-harness"},
        {"text": "The connector came loose in 7 of 40 samples.", "note_id": "lessons-learned-camera-harness"},
        {"text": "Quarterly marketing budget approved for social campaigns.",
         "note_id": "lessons-learned-camera-harness"},
        {"text": "Anything at all here.", "note_id": "no-such-note"},
        {"text": "", "note_id": "glossary-pdm-terms"},
    ])
    good, numbers, unrelated, unknown, empty = results
    assert good["supported"] and good["similarity"] >= store.claim_threshold
    assert not numbers["supported"] and numbers["missing_values"] == ["7"]
    assert not unrelated["supported"] and "low similarity" in unrelated["reason"]
    assert not unknown["supported"] and unknown["reason"] == "cited note does not exist"
    assert not empty["supported"]


def test_claim_check_without_embeddings_checks_values_only(settings):
    plain = NoteStore(settings.notes_dir)
    ok, bad = plain.check_claims([
        {"text": "The bracket moved by 0.4 degrees.", "note_id": "decision-radar-bracket-material"},
        {"text": "The bracket moved by 0,9 degrees.", "note_id": "decision-radar-bracket-material"},
    ])
    assert ok["supported"] and ok["similarity"] is None
    assert not bad["supported"] and bad["missing_values"] == ["0.9"]
    with pytest.raises(NoteError):
        plain.check_claims([{"text": "x", "note_id": "y"}] * 51)


async def test_mcp_tools_expose_modes_and_claim_check(settings, store):
    mcp = build_mcp_server(store, ProductDB(settings.product_data))
    async with Client(mcp) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
        mode_schema = str(tools["search_notes"].input_schema["properties"]["mode"])
        assert "semantic" in mode_schema and "hybrid" in mode_schema
        res = await client.call_tool("search_notes", {"query": "strain relief clip", "mode": "semantic"})
        assert res.structured_content["result"][0]["mode"] == "semantic"
        res = await client.call_tool("check_claims", {"claims": [
            {"text": "A strain relief clip was added at the harness exit.",
             "note_id": "lessons-learned-camera-harness"}]})
        assert res.structured_content["result"][0]["supported"] is True
        bad = await client.call_tool("search_notes", {"query": "x", "mode": "fuzzy"})
        assert bad.is_error
