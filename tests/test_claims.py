import json

from teambrain.agents.common import extract_claims
from teambrain.app import LocalCluster
from teambrain.knowledge.store import NoteStore
from teambrain.llm import LLMResult, OfflineLLM, ToolCallRecord


def test_a_citation_covers_the_sentences_before_it():
    text = ("The bracket moved too much in the vibration test. The material was changed to aluminium "
            "[note:radar]. The part PN-10021 is released [part:PN-10021].")
    claims = extract_claims(text)
    assert [c["text"] for c in claims] == ["The bracket moved too much in the vibration test.",
                                           "The material was changed to aluminium"]
    assert all(c["note_ids"] == ["radar"] for c in claims)  # part citations are not note claims


def test_neighbouring_citations_share_one_statement_and_short_pieces_are_skipped():
    claims = extract_claims("Both notes say that new colleagues join the weekly sync [note:a] [note:b]. "
                            "See also [note:c].")
    assert claims == [{"text": "Both notes say that new colleagues join the weekly sync", "note_ids": ["a", "b"]}]
    assert extract_claims("No citations in this sentence at all.") == []


class InventingLLM(OfflineLLM):
    """Looks up the right note, then states a value that is not in it (a typical hallucination)."""

    async def run_tools(self, system, prompt, tools, execute, max_steps=6):
        if "search_notes" not in {t.name for t in tools}:
            return await super().run_tools(system, prompt, tools, execute, max_steps)
        text, _ = await execute("search_notes", {"query": "camera harness connector", "limit": 1})
        note_id = json.loads(text)[0]["id"]
        answer = (f"The connector came loose in 9 of 40 samples during the endurance test [note:{note_id}]. "
                  f"A strain relief clip was added at the harness exit [note:{note_id}].")
        return LLMResult(answer, [ToolCallRecord("search_notes", {}, text)])


async def test_invented_value_is_reported_by_the_coordinator(settings, fake_embedder):
    store = NoteStore(settings.notes_dir, embedder=fake_embedder, index_dir=settings.index_dir)
    async with LocalCluster(settings, llm=InventingLLM(), store=store) as cluster:
        state = await cluster.coordinator.ask("What did we learn from the camera harness problem?")
    assert state["grounded"]  # the citation itself is real ...
    assert state["claims_checked"] == 2
    assert len(state["weak_claims"]) == 1  # ... but one statement is not backed by the note
    weak = state["weak_claims"][0]
    assert "9 of 40" in weak["text"] and weak["reason"].endswith(": 9")


async def test_offline_answers_pass_the_claim_check(settings, fake_embedder):
    store = NoteStore(settings.notes_dir, embedder=fake_embedder, index_dir=settings.index_dir)
    async with LocalCluster(settings, store=store) as cluster:
        state = await cluster.coordinator.ask("How is a part released in the PDM system?")
        api = cluster.coordinator_app()
    assert state["claims_checked"] >= 1 and state["weak_claims"] == []
    assert api is not None
