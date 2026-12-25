import os
import re
import shutil
import zlib
from pathlib import Path

import numpy as np
import pytest

from teambrain.config import Settings
from teambrain.knowledge.embeddings import Embedder, normalize

DATA = Path(__file__).resolve().parents[1] / "data"

# Servers started by the tests read the environment: never download a model during the test run.
os.environ.setdefault("TEAMBRAIN_EMBEDDINGS", "off")


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Settings that point at a private copy of the notes, so tests can add notes safely."""
    notes = tmp_path / "notes"
    shutil.copytree(DATA / "notes", notes)
    return Settings(provider="offline", notes_dir=notes, product_data=DATA / "product_data.json",
                    index_dir=tmp_path / "index")


class FakeEmbedder(Embedder):
    """Deterministic bag-of-words hashing embedder: texts that share words get similar vectors.
    Lets the tests exercise chunking, FAISS, hybrid search and the claim check without a model."""

    name = "fake:hashing"
    dim = 256
    max_tokens = 512

    def __init__(self) -> None:
        self.calls: list[int] = []
        self.fail = False

    def embed(self, texts: list[str]) -> np.ndarray:
        from teambrain.knowledge.embeddings import EmbeddingError

        if self.fail:
            raise EmbeddingError("embedding service down")
        self.calls.append(len(texts))
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                if len(word) > 2:
                    out[row, zlib.crc32(word.encode()) % self.dim] += 1.0
        out[:, 0] += 1e-3  # no zero vectors
        return normalize(out)

    def count_tokens(self, text: str) -> int:
        return len(text.split())


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()
