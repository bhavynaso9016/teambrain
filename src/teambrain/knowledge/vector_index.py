"""FAISS vector index over note chunks, saved to disk and updated incrementally.

Every chunk vector is stored together with a hash of the chunk text. When the notes change, only chunks
with new text are embedded; the vectors of unchanged chunks are taken from the current index (or from the
saved one after a restart) and chunks of deleted notes are dropped.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

from teambrain.knowledge.chunking import Chunk
from teambrain.knowledge.embeddings import Embedder

log = logging.getLogger(__name__)

META_VERSION = 2


def chunk_hash(chunk: Chunk) -> str:
    """The vector depends only on the embedded text, so the text is the cache key."""
    return hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class BuildReport:
    """What a build did: 'loaded' (nothing embedded), 'updated' (some vectors reused) or 'built'."""

    status: str
    chunks: int
    embedded: int
    reused: int
    removed: int

    def __str__(self) -> str:
        if self.status == "updated":
            return (f"updated ({self.chunks} chunks: {self.embedded} embedded, {self.reused} reused, "
                    f"{self.removed} removed)")
        return f"{self.status} ({self.chunks} chunks)"


class VectorIndex:
    """Exact inner-product search (IndexFlatIP). The vectors are normalised, so scores are cosine
    similarities. A few thousand chunks need no approximate index (see docs/adr/0004)."""

    def __init__(self, embedder: Embedder, index_dir: Path | None = None) -> None:
        self.embedder = embedder
        self.index_dir = Path(index_dir) if index_dir else None
        self.chunks: list[Chunk] = []
        self.hashes: list[str] = []
        self.index: faiss.Index | None = None

    def __len__(self) -> int:
        return len(self.chunks)

    # ------------------------------------------------------------------ build / persist
    def build(self, chunks: list[Chunk]) -> BuildReport:
        """Make the index hold exactly these chunks, embedding only chunk texts it has not seen."""
        known, previous = self._known_vectors()
        hashes = [chunk_hash(c) for c in chunks]
        missing = list(dict.fromkeys(h for h in hashes if h not in known))
        if missing:
            text_of = dict(zip(hashes, (c.text for c in chunks), strict=True))
            vectors = self.embedder.embed([text_of[h] for h in missing])
            known.update(zip(missing, vectors, strict=True))
        before = set(previous)
        reused = sum(1 for h in hashes if h in before)
        removed = len(before - set(hashes))
        self._replace(chunks, hashes, [known[h] for h in hashes])
        if hashes == previous:
            status = "loaded"
        else:
            status = "updated" if reused else "built"
            self._save()
        return BuildReport(status, len(chunks), len(missing), reused, removed)

    def add(self, chunks: list[Chunk], save: bool = True) -> None:
        """Append chunks of a new note (embeds only these chunks)."""
        if not chunks:
            return
        vectors = self.embedder.embed([c.text for c in chunks])
        if self.index is None:
            self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(np.asarray(vectors, dtype=np.float32))
        self.chunks += chunks
        self.hashes += [chunk_hash(c) for c in chunks]
        if save:
            self._save()

    def _replace(self, chunks: list[Chunk], hashes: list[str], vectors: list[np.ndarray]) -> None:
        self.chunks, self.hashes = list(chunks), list(hashes)
        if not vectors:
            self.index = None
            return
        matrix = np.vstack(vectors).astype(np.float32)
        self.index = faiss.IndexFlatIP(matrix.shape[1])
        self.index.add(matrix)

    def _known_vectors(self) -> tuple[dict[str, np.ndarray], list[str]]:
        """hash -> vector of the current index, or of the saved index when nothing is loaded yet,
        plus the hashes in index order."""
        if self.index is not None and self.hashes:
            index, hashes = self.index, self.hashes
        else:
            loaded = self._load()
            if loaded is None:
                return {}, []
            index, hashes = loaded
        return {h: index.reconstruct(i) for i, h in enumerate(hashes)}, list(hashes)

    def _paths(self) -> tuple[Path, Path] | None:
        if self.index_dir is None:
            return None
        safe = "".join(c if c.isalnum() else "_" for c in self.embedder.name)
        return self.index_dir / f"{safe}.faiss", self.index_dir / f"{safe}.json"

    def _save(self) -> None:
        paths = self._paths()
        if paths is None or self.index_dir is None:
            return
        if self.index is None:
            for path in paths:
                path.unlink(missing_ok=True)
            return
        self.index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(paths[0]))
        meta = {"version": META_VERSION, "embedder": self.embedder.name, "hashes": self.hashes}
        paths[1].write_text(json.dumps(meta), encoding="utf-8")

    def _load(self) -> tuple[faiss.Index, list[str]] | None:
        paths = self._paths()
        if paths is None or not paths[0].is_file() or not paths[1].is_file():
            return None
        try:
            meta = json.loads(paths[1].read_text(encoding="utf-8"))
            if meta.get("version") != META_VERSION or meta.get("embedder") != self.embedder.name:
                return None
            hashes = [str(h) for h in meta["hashes"]]
            index = faiss.read_index(str(paths[0]))
            if index.ntotal != len(hashes):
                return None
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            log.warning("Saved vector index ignored: %s", exc)
            return None
        return index, hashes

    # ------------------------------------------------------------------ search
    def search_vector(self, vector: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        if self.index is None or not self.chunks:
            return []
        k = min(k, len(self.chunks))
        scores, ids = self.index.search(np.asarray(vector, dtype=np.float32).reshape(1, -1), k)
        return [(self.chunks[i], float(s)) for s, i in zip(scores[0], ids[0], strict=True) if i >= 0]

    def search(self, query: str, k: int = 10) -> list[tuple[Chunk, float]]:
        return self.search_vector(self.embedder.embed([query])[0], k)

    def vectors_for(self, note_id: str) -> tuple[list[Chunk], np.ndarray]:
        """Chunks of one note and their stored vectors (used by the claim check)."""
        positions = [i for i, c in enumerate(self.chunks) if c.note_id == note_id]
        if self.index is None or not positions:
            return [], np.zeros((0, 1), dtype=np.float32)
        return [self.chunks[i] for i in positions], np.vstack([self.index.reconstruct(i) for i in positions])
