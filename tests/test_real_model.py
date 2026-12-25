"""Runs only when the real model is on disk (`teambrain download-model`, or TEAMBRAIN_TEST_MODEL_DIR),
or always with TEAMBRAIN_REQUIRE_MODEL=1."""

import os
from pathlib import Path

import numpy as np
import pytest

from teambrain.eval import run_claim_eval, run_search_eval
from teambrain.knowledge.store import NoteStore

MODEL_DIR = Path(os.environ.get("TEAMBRAIN_TEST_MODEL_DIR",
                                Path(__file__).resolve().parents[1] / ".models" / "all-MiniLM-L6-v2"))

# CI sets TEAMBRAIN_REQUIRE_MODEL=1 in the job that downloads the model, so a missing model fails there
# instead of being skipped silently.
REQUIRED = os.environ.get("TEAMBRAIN_REQUIRE_MODEL") == "1"
pytestmark = pytest.mark.skipif(not REQUIRED and not (MODEL_DIR / "tokenizer.json").is_file(),
                                reason=f"embedding model not found in {MODEL_DIR}")


@pytest.fixture(scope="module")
def embedder():
    from teambrain.knowledge.embeddings import MiniLMEmbedder

    return MiniLMEmbedder(MODEL_DIR)


def test_model_output_matches_sentence_transformers(embedder):
    v = embedder.embed(["A man is eating food.", "A man is eating a piece of bread.", "A man is riding a horse."])
    assert v.shape == (3, 384)
    # Reference cosine similarity for these two sentences with all-MiniLM-L6-v2 is about 0.755.
    assert abs(float(v[0] @ v[1]) - 0.755) < 0.01
    assert float(v[0] @ v[1]) > float(v[0] @ v[2])
    assert embedder.count_tokens("Hello world") == 4  # [CLS] hello world [SEP]


def test_long_text_is_truncated_not_rejected(embedder):
    assert np.isfinite(embedder.embed(["word " * 2000])).all()


def test_search_and_claim_evals_with_the_real_model(settings, embedder):
    store = NoteStore(settings.notes_dir, embedder=embedder, index_dir=settings.index_dir)
    search = run_search_eval(store)
    assert search["modes"]["hybrid"]["hit_at_1"] >= 0.9
    assert search["modes"]["semantic"]["by_kind"]["paraphrase"] > search["modes"]["keyword"]["by_kind"]["paraphrase"]
    claims = run_claim_eval(store)
    assert claims["false_alarms"].startswith("0/")
    assert claims["detection_recall"] >= 0.7
