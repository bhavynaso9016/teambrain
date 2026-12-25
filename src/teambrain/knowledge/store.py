"""The team second brain: Markdown notes with keyword (TF-IDF), semantic (embeddings + FAISS) and hybrid
search, plus a check whether a claim is supported by the note it cites."""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from teambrain.knowledge.chunking import Chunk, chunk_note
from teambrain.knowledge.embeddings import Embedder, EmbeddingError
from teambrain.knowledge.vector_index import BuildReport, VectorIndex

if TYPE_CHECKING:
    from teambrain.config import Settings

log = logging.getLogger(__name__)

SEARCH_MODES = ("hybrid", "semantic", "keyword")
# Hybrid score = cosine similarity + KEYWORD_WEIGHT * keyword score. On evals/search_questions.json every
# weight from 0.3 to 0.7 gave the same, best result (see README); 0.5 sits in the middle of that range.
KEYWORD_WEIGHT = 0.5
PASSAGE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
# Ids and ISO dates count as one value, so the "09" of a date does not match a claimed "9".
NUMBER_RE = re.compile(r"\b(?:PN-\d{5}|CR-\d{4}-\d{3}|\d{4}-\d{2}-\d{2})\b|\d+(?:[.,]\d+)?")
ID_PATTERN = re.compile(r"\b(?:PN-\d{5}|CR-\d{4}-\d{3}|MOD-[A-Z]+-[A-Z]+)\b")
_SLUG_RE = re.compile(r"[^a-z0-9]+")


class NoteError(ValueError):
    """Raised for invalid note input or unknown note ids."""


FolderSignature = tuple[tuple[str, int, int], ...]


@dataclass
class SyncReport:
    """What changed in the notes folder since the last sync and what the vector index did about it."""

    added: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    notes: int = 0
    index: BuildReport | None = None
    error: str | None = None

    @property
    def has_changes(self) -> bool:
        return bool(self.added or self.changed or self.deleted)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["index"] = asdict(self.index) if self.index else None
        return data

    def __str__(self) -> str:
        parts = [f"{len(self.added)} added", f"{len(self.changed)} changed", f"{len(self.deleted)} deleted"]
        text = f"{self.notes} notes: " + ", ".join(parts)
        if self.error:
            return f"{text}; {self.error}"
        return text + (f"; vector index {self.index}" if self.index else "; keyword search only")


@dataclass
class Note:
    id: str
    title: str
    body: str
    date: str = ""
    tags: list[str] = field(default_factory=list)
    author: str = ""

    def snippet(self, length: int = 220) -> str:
        text = " ".join(self.body.split())
        return text if len(text) <= length else text[: length - 3].rsplit(" ", 1)[0] + "..."

    def to_dict(self) -> dict:
        return {"id": self.id, "title": self.title, "date": self.date, "tags": self.tags,
                "author": self.author, "body": self.body}


def _parse_tags(value: str) -> list[str]:
    value = value.strip().strip("[]")
    return [t.strip() for t in value.split(",") if t.strip()]


def parse_note(note_id: str, text: str) -> Note:
    """Parse a note with a simple front matter block (title, date, tags, author)."""
    meta: dict[str, str] = {}
    body = text
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            for line in parts[1].strip().splitlines():
                if ":" in line:
                    key, value = line.split(":", 1)
                    meta[key.strip().lower()] = value.strip()
            body = parts[2]
    title = meta.get("title") or note_id.replace("-", " ").capitalize()
    return Note(id=note_id, title=title, body=body.strip(), date=meta.get("date", ""),
                tags=_parse_tags(meta.get("tags", "")), author=meta.get("author", ""))


def slugify(title: str) -> str:
    slug = _SLUG_RE.sub("-", title.lower()).strip("-")
    return slug[:60].strip("-") or "note"


def _numbers(text: str) -> set[str]:
    """Numbers and ids in a text, normalised (decimal comma -> dot, no leading zeros)."""
    found = set()
    for token in NUMBER_RE.findall(text.upper()):
        token = token.replace(",", ".")
        if token.isdigit():
            token = token.lstrip("0") or "0"
        elif token.replace(".", "", 1).isdigit():
            token = format(float(token), "g")
        found.add(token)
    return found


class NoteStore:
    """Loads notes from a folder, searches them and stores new notes as Markdown files.

    Without an embedder only keyword search is available. With an embedder every note is split into
    chunks, the chunks are embedded and kept in a FAISS index (saved in index_dir).

    The folder is the source of truth: notes edited, added or deleted outside TeamBrain (in an editor, by
    git pull, by a sync tool) are picked up by sync(). With sync_interval set, search, read and claim
    checks call maybe_sync() first, which looks at file names, sizes and modification times at most once
    per interval and syncs only when they changed (see docs/adr/0005)."""

    def __init__(self, notes_dir: Path, embedder: Embedder | None = None, index_dir: Path | None = None,
                 chunk_tokens: int = 200, claim_threshold: float = 0.6, sync_interval: float | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.notes_dir = Path(notes_dir)
        if not self.notes_dir.is_dir():
            raise NoteError(f"Notes folder not found: {self.notes_dir}")
        # Re-entrant: search() and check_claims() call maybe_sync() while holding it.
        self._lock = threading.RLock()
        self.notes: dict[str, Note] = {}
        self.embedder = embedder
        self.vectors = VectorIndex(embedder, index_dir) if embedder else None
        self.chunk_tokens = min(chunk_tokens, embedder.max_tokens) if embedder else chunk_tokens
        self.claim_threshold = claim_threshold
        self.sync_interval = sync_interval
        self._clock = clock
        self._passage_cache: dict[str, tuple[tuple[str, int], np.ndarray]] = {}
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix: Any = None
        self._ids: list[str] = []
        self._signature: FolderSignature = ()
        self._last_check = 0.0
        self.index_status = "keyword only"
        self.last_sync = self.sync()

    @property
    def default_mode(self) -> str:
        return "hybrid" if self.vectors is not None else "keyword"

    def folder_signature(self) -> FolderSignature:
        """Name, size and modification time of every note file: cheap to compute, changes on every edit."""
        entries = []
        for path in sorted(self.notes_dir.glob("*.md")):
            try:
                stat = path.stat()
            except FileNotFoundError:  # deleted between glob and stat
                continue
            entries.append((path.name, stat.st_size, stat.st_mtime_ns))
        return tuple(entries)

    def sync(self) -> SyncReport:
        """Read the notes folder again and bring the keyword and vector indexes up to date.

        Only chunks whose text changed are embedded again; chunks of deleted notes are removed."""
        with self._lock:
            signature = self.folder_signature()
            notes: dict[str, Note] = {}
            for name, _, _ in signature:
                path = self.notes_dir / name
                try:
                    notes[path.stem] = parse_note(path.stem, path.read_text(encoding="utf-8"))
                except (OSError, UnicodeDecodeError) as exc:
                    log.warning("Note %s skipped: %s", name, exc)
            report = SyncReport(
                added=sorted(set(notes) - set(self.notes)),
                changed=sorted(i for i in set(notes) & set(self.notes) if notes[i] != self.notes[i]),
                deleted=sorted(set(self.notes) - set(notes)),
                notes=len(notes),
            )
            self.notes = notes
            for note_id in report.changed + report.deleted:
                self._passage_cache.pop(note_id, None)
            self._build_index()
            if self.vectors is not None:
                try:
                    report.index = self.vectors.build([c for n in self.notes.values() for c in self._chunks(n)])
                except EmbeddingError as exc:
                    # Keyword search is up to date; semantic search keeps the old vectors (chunks of deleted
                    # notes are filtered out) and the next sync tries again.
                    report.error = f"vector index not updated: {exc}"
                    self.index_status = f"stale ({report.error})"
                    log.warning("Notes synced without embeddings: %s", exc)
                    self.last_sync = report
                    return report
                self.index_status = f"{report.index}, {self._embedder().name}"
            self._signature = signature
            self._last_check = self._clock()
            self.last_sync = report
            if report.has_changes:
                log.info("Notes synced: %s", report)
            return report

    def reload(self) -> SyncReport:
        """Kept for compatibility: same as sync()."""
        return self.sync()

    def maybe_sync(self) -> SyncReport | None:
        """Sync if auto-sync is on, the interval has passed and the folder changed. Returns the report or None."""
        if self.sync_interval is None:
            return None
        now = self._clock()
        if now - self._last_check < self.sync_interval:
            return None
        with self._lock:
            self._last_check = now
            if self.folder_signature() == self._signature:
                return None
            return self.sync()

    def _embedder(self) -> Embedder:
        if self.embedder is None:
            raise RuntimeError("No embedding model configured")
        return self.embedder

    def _vector_index(self) -> VectorIndex:
        if self.vectors is None:
            raise RuntimeError("No embedding model configured")
        return self.vectors

    def _chunks(self, note: Note) -> list[Chunk]:
        return chunk_note(note.id, note.title, note.body, self._embedder().count_tokens, self.chunk_tokens)

    def _build_index(self) -> None:
        self._ids = list(self.notes)
        docs = [self._index_text(self.notes[i]) for i in self._ids]
        if not docs:
            self._vectorizer, self._matrix = None, None
            return
        self._vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True,
                                           token_pattern=r"(?u)\b[\w-]{2,}\b")
        self._matrix = self._vectorizer.fit_transform(docs)

    @staticmethod
    def _index_text(note: Note) -> str:
        # Title and tags count twice so short notes with a clear title rank well.
        return " ".join([note.title, note.title, " ".join(note.tags), " ".join(note.tags), note.body])

    def get(self, note_id: str) -> Note:
        self.maybe_sync()
        note = self.notes.get(note_id)
        if note is None:
            raise NoteError(f"Note '{note_id}' not found")
        return note

    def _keyword_scores(self, query: str) -> np.ndarray:
        if self._matrix is None or self._vectorizer is None:
            return np.zeros(0)
        q_vec = self._vectorizer.transform([query])
        scores = (self._matrix @ q_vec.T).toarray().ravel()
        # Exact ids (part numbers, change requests, modules) are strong signals.
        for ident in set(ID_PATTERN.findall(query.upper())):
            for idx, note_id in enumerate(self._ids):
                note = self.notes[note_id]
                if ident in note.body or ident in note.tags:
                    scores[idx] += 0.5
        return scores

    def _keyword_ranking(self, query: str) -> list[tuple[str, float]]:
        scores = self._keyword_scores(query)
        order: list[int] = [int(i) for i in np.argsort(-scores)] if len(scores) else []
        return [(self._ids[i], float(scores[i])) for i in order if scores[i] > 0]

    def _semantic_ranking(self, query: str) -> tuple[list[tuple[str, float]], dict[str, Chunk]]:
        """Notes ranked by their best matching chunk."""
        best: dict[str, tuple[float, Chunk]] = {}
        for chunk, score in self._vector_index().search(query, k=max(20, 4 * len(self.notes))):
            if chunk.note_id in self.notes and (chunk.note_id not in best or score > best[chunk.note_id][0]):
                best[chunk.note_id] = (score, chunk)
        ranking = sorted(((nid, sc) for nid, (sc, _) in best.items()), key=lambda x: -x[1])
        return ranking, {nid: ch for nid, (_, ch) in best.items()}

    def search(self, query: str, limit: int = 5, mode: str | None = None) -> list[dict]:
        query = (query or "").strip()
        if not query:
            raise NoteError("Search query must not be empty")
        if len(query) > 2000:
            raise NoteError("Search query is too long (max 2,000 characters)")
        mode = (mode or self.default_mode).lower()
        if mode not in SEARCH_MODES:
            raise NoteError(f"Unknown search mode '{mode}'. Use one of: {', '.join(SEARCH_MODES)}")
        limit = max(1, min(int(limit), 20))
        self.maybe_sync()
        with self._lock:
            return self._search(query, limit, mode)

    def _search(self, query: str, limit: int, mode: str) -> list[dict]:
        if mode != "keyword" and self.vectors is None:
            mode = "keyword"  # no embedding model configured
        best_chunks: dict[str, Chunk] = {}
        if mode == "keyword":
            ranking = self._keyword_ranking(query)
        else:
            try:
                semantic, best_chunks = self._semantic_ranking(query)
            except EmbeddingError as exc:  # e.g. the embeddings API is down: keep answering
                log.warning("Semantic search failed, using keyword search: %s", exc)
                mode, ranking = "keyword", self._keyword_ranking(query)
            else:
                if mode == "semantic":
                    ranking = semantic
                else:
                    fused = {note_id: score for note_id, score in semantic}
                    for note_id, score in self._keyword_ranking(query):
                        fused[note_id] = fused.get(note_id, 0.0) + KEYWORD_WEIGHT * score
                    ranking = sorted(fused.items(), key=lambda x: -x[1])
        hits = []
        for note_id, score in ranking[:limit]:
            note = self.notes[note_id]
            chunk = best_chunks.get(note_id)
            snippet = Note(note.id, note.title, chunk.content).snippet() if chunk else note.snippet()
            hits.append({"id": note.id, "title": note.title, "date": note.date, "tags": note.tags,
                         "score": round(float(score), 4), "snippet": snippet, "mode": mode})
        return hits

    def _passage_vectors(self, note: Note) -> np.ndarray:
        """Vectors of the note's title, its sentences and each pair of neighbouring sentences.

        A claim is usually one sentence, so it is compared with sentence-sized passages; a whole chunk
        would dilute the similarity. Cached per note until the note changes."""
        key = (note.id, hash(note.body))
        cached = self._passage_cache.get(note.id)
        if cached is not None and cached[0] == key:
            return cached[1]
        sentences = [" ".join(x.split()) for x in PASSAGE_SPLIT.split(note.body) if len(x.split()) >= 3]
        pairs = [f"{a} {b}" for a, b in zip(sentences, sentences[1:], strict=False)]
        passages = [note.title, *sentences, *pairs]
        vectors = self._embedder().embed(passages) if passages else np.zeros((0, 1), dtype=np.float32)
        self._passage_cache[note.id] = (key, vectors)
        return vectors

    def check_claims(self, claims: list[dict]) -> list[dict]:
        """Is each claim supported by the note it cites?

        A claim is supported when every number and id in it appears in the note and, if an embedding model
        is configured, its best cosine similarity to a chunk of the note reaches claim_threshold.
        This catches invented values and statements that the cited note does not talk about. It cannot
        prove a claim true, so it flags answers for review instead of blocking them."""
        if len(claims) > 50:
            raise NoteError("At most 50 claims per call")
        self.maybe_sync()
        with self._lock:
            return self._check_claims(claims)

    def _check_claims(self, claims: list[dict]) -> list[dict]:
        texts = [str(c.get("text", "")).strip() for c in claims]
        claim_vectors = None
        if self.vectors is not None and any(texts):
            try:
                claim_vectors = self._embedder().embed([t or "-" for t in texts])
            except EmbeddingError as exc:
                log.warning("Claim embedding failed, checking numbers only: %s", exc)
        results = []
        for i, (claim, text) in enumerate(zip(claims, texts, strict=True)):
            note_id = str(claim.get("note_id", "")).strip()
            result: dict[str, Any] = {"text": text, "note_id": note_id, "supported": False, "similarity": None,
                                      "missing_values": [], "reason": ""}
            note = self.notes.get(note_id)
            if not text:
                result["reason"] = "empty claim"
            elif note is None:
                result["reason"] = "cited note does not exist"
            else:
                missing = sorted(_numbers(text) - _numbers(f"{note.title} {note.date} {note.body}"))
                result["missing_values"] = missing
                similarity = None
                if claim_vectors is not None:
                    vectors = self._passage_vectors(note)
                    if len(vectors):
                        similarity = round(float(np.max(vectors @ claim_vectors[i])), 3)
                result["similarity"] = similarity
                if missing:
                    result["reason"] = "values not found in the note: " + ", ".join(missing)
                elif similarity is not None and similarity < self.claim_threshold:
                    result["reason"] = f"low similarity to the note ({similarity} < {self.claim_threshold})"
                else:
                    result["supported"] = True
                    result["reason"] = "supported" if similarity is not None else "values found (no embeddings)"
            results.append(result)
        return results

    def add(self, title: str, body: str, tags: list[str] | None = None, author: str = "team") -> Note:
        title = (title or "").strip()
        body = (body or "").strip()
        if not 3 <= len(title) <= 120:
            raise NoteError("Title must have 3 to 120 characters")
        if len(body) < 10:
            raise NoteError("Body must have at least 10 characters")
        if len(body) > 20_000:
            raise NoteError("Body is too long (max 20,000 characters)")
        clean_tags = [re.sub(r"[^\w-]", "", t)[:40] for t in (tags or [])]
        clean_tags = [t for t in clean_tags if t][:10]
        with self._lock:
            base = slugify(title)
            note_id, n = base, 2
            while (self.notes_dir / f"{note_id}.md").exists():
                note_id, n = f"{base}-{n}", n + 1
            note = Note(id=note_id, title=title.replace("\n", " "), body=body,
                        date=date.today().isoformat(), tags=clean_tags, author=author[:60])
            text = (f"---\ntitle: {note.title}\ndate: {note.date}\ntags: [{', '.join(note.tags)}]\n"
                    f"author: {note.author}\n---\n{note.body}\n")
            (self.notes_dir / f"{note_id}.md").write_text(text, encoding="utf-8")
            self.notes[note_id] = note
            self._build_index()
            if self.vectors is not None:  # only the new note is embedded
                self.vectors.add(self._chunks(note))
            # The new file is already indexed: remember it so the next maybe_sync() does not re-read it.
            self._signature = self.folder_signature()
        return note


def store_from_settings(settings: Settings) -> NoteStore:
    """NoteStore with the embedder chosen in the settings (TEAMBRAIN_EMBEDDINGS)."""
    from teambrain.knowledge.embeddings import make_embedder

    embedder = make_embedder(settings.embeddings, settings.embed_model_dir, settings.openai_embed_model)
    return NoteStore(settings.notes_dir, embedder=embedder, index_dir=settings.index_dir,
                     claim_threshold=settings.claim_threshold, sync_interval=settings.sync_interval)
