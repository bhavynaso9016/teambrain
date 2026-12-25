import pytest

from teambrain.knowledge.store import NoteError, NoteStore, parse_note, slugify


def test_parse_note_front_matter():
    note = parse_note("x", "---\ntitle: Hello\ndate: 2026-01-02\ntags: [a, b]\nauthor: me\n---\nBody text.")
    assert (note.title, note.date, note.tags, note.author, note.body) == (
        "Hello", "2026-01-02", ["a", "b"], "me", "Body text.")


def test_parse_note_without_front_matter_uses_id_as_title():
    note = parse_note("my-note", "Just text")
    assert note.title == "My note" and note.body == "Just text"


def test_search_ranks_decision_note_first(settings):
    store = NoteStore(settings.notes_dir)
    hits = store.search("why did we change the radar bracket material")
    assert hits[0]["id"] == "decision-radar-bracket-material"
    assert hits[0]["score"] > hits[1]["score"]


def test_search_boosts_exact_ids(settings):
    hits = NoteStore(settings.notes_dir).search("PN-10055")
    assert hits[0]["id"] == "lessons-learned-camera-harness"


def test_search_rejects_empty_query(settings):
    with pytest.raises(NoteError):
        NoteStore(settings.notes_dir).search("  ")


def test_add_note_writes_file_and_is_searchable(settings):
    store = NoteStore(settings.notes_dir)
    note = store.add("Decision - wiper motor supplier", "We keep supplier S-02 for the wiper motor in 2027.",
                     ["decision", "wiper motor!"])
    assert (settings.notes_dir / f"{note.id}.md").is_file()
    assert note.tags == ["decision", "wipermotor"]
    assert store.search("wiper motor supplier")[0]["id"] == note.id
    # A new store reads the saved file back with the same content.
    assert NoteStore(settings.notes_dir).get(note.id).body == note.body


def test_add_note_never_overwrites(settings):
    store = NoteStore(settings.notes_dir)
    first = store.add("Same title", "First body text here.")
    second = store.add("Same title", "Second body text here.")
    assert first.id != second.id


@pytest.mark.parametrize("title,body", [("", "long enough body"), ("ok title", "short"), ("x" * 200, "body text ok")])
def test_add_note_validation(settings, title, body):
    with pytest.raises(NoteError):
        NoteStore(settings.notes_dir).add(title, body)


def test_get_unknown_note(settings):
    with pytest.raises(NoteError):
        NoteStore(settings.notes_dir).get("does-not-exist")


def test_slugify():
    assert slugify("Decision: Radar / Bracket!") == "decision-radar-bracket"
    assert slugify("!!!") == "note"
