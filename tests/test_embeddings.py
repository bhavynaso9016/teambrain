from types import SimpleNamespace

import numpy as np
import pytest

from teambrain.knowledge.embeddings import (
    EmbeddingError,
    MiniLMEmbedder,
    OpenAIEmbedder,
    make_embedder,
    mean_pool,
    normalize,
)


def test_mean_pool_ignores_padding():
    tokens = np.array([[[1.0, 1.0], [3.0, 3.0], [100.0, 100.0]]], dtype=np.float32)
    mask = np.array([[1, 1, 0]])
    assert mean_pool(tokens, mask).tolist() == [[2.0, 2.0]]


def test_normalize_gives_unit_vectors():
    v = normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(np.linalg.norm(v[0]), 1.0) and np.all(np.isfinite(v))


class FakeOpenAI:
    def __init__(self, fail=False, drop=False):
        self.requests, self.fail, self.drop = [], fail, drop
        self.embeddings = SimpleNamespace(create=self.create)

    def create(self, model, input):
        self.requests.append({"model": model, "input": list(input)})
        if self.fail:
            raise RuntimeError("rate limit")
        items = [SimpleNamespace(index=i, embedding=[float(len(t)), 1.0, 0.0]) for i, t in enumerate(input)]
        items = items[:-1] if self.drop else items
        return SimpleNamespace(data=list(reversed(items)))  # the API does not promise the order


def test_openai_embedder_batches_keeps_order_and_normalises():
    client = FakeOpenAI()
    emb = OpenAIEmbedder("text-embedding-3-small", client=client, batch_size=2)
    vectors = emb.embed(["a", "bbb", "cc"])
    assert [r["input"] for r in client.requests] == [["a", "bbb"], ["cc"]]
    assert client.requests[0]["model"] == "text-embedding-3-small"
    assert vectors.shape == (3, 3) and np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert vectors[1][0] > vectors[0][0]  # longer text -> larger first component, order kept
    assert emb.embed([]).shape[0] == 0


def test_openai_embedder_errors_are_wrapped():
    with pytest.raises(EmbeddingError, match="rate limit"):
        OpenAIEmbedder(client=FakeOpenAI(fail=True)).embed(["x"])
    with pytest.raises(EmbeddingError, match="different number"):
        OpenAIEmbedder(client=FakeOpenAI(drop=True)).embed(["x", "y"])


def test_make_embedder_settings(tmp_path):
    assert make_embedder("off", tmp_path) is None
    with pytest.raises(ValueError):
        make_embedder("word2vec", tmp_path)
    # Missing local model without download: TeamBrain keeps working with keyword search.
    assert make_embedder("local", tmp_path / "missing", auto_download=False) is None


def test_local_embedder_needs_model_files(tmp_path):
    with pytest.raises(EmbeddingError, match="download-model"):
        MiniLMEmbedder(tmp_path)
