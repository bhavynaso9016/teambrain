"""Text embeddings for semantic search and the claim check.

* MiniLMEmbedder - runs the Hugging Face model sentence-transformers/all-MiniLM-L6-v2 locally: the Hugging
  Face `tokenizers` library turns text into tokens and ONNX Runtime runs the model (no PyTorch needed).
  The vectors are mean-pooled over the tokens and L2-normalised, as in sentence-transformers.
* OpenAIEmbedder - the OpenAI embeddings API (text-embedding-3-small by default).

Every embedder returns float32 vectors with length 1, so a dot product is the cosine similarity.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

HF_REPO = "sentence-transformers/all-MiniLM-L6-v2"
# Files needed from the Hugging Face repo (the repo ships an ONNX export next to the PyTorch weights).
HF_FILES = {"model.onnx": "onnx/model.onnx", "tokenizer.json": "tokenizer.json"}


class EmbeddingError(RuntimeError):
    """The embedding model is missing or could not embed the text."""


def normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


class Embedder(ABC):
    name = "base"
    dim = 0
    max_tokens = 512

    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """Return one normalised float32 vector per text, shape (len(texts), dim)."""

    def count_tokens(self, text: str) -> int:
        """Token count used for chunking. Embedders without a tokenizer estimate it from words."""
        return int(len(text.split()) * 1.3) + 1


class MiniLMEmbedder(Embedder):
    """all-MiniLM-L6-v2 (384 dimensions) with the Hugging Face tokenizer and ONNX Runtime."""

    dim = 384
    max_tokens = 256  # the model was trained on inputs of up to 256 word pieces

    def __init__(self, model_dir: Path, batch_size: int = 32) -> None:
        model_dir = Path(model_dir)
        onnx_path = _first_existing(model_dir, ["model.onnx", "onnx/model.onnx"])
        tok_path = _first_existing(model_dir, ["tokenizer.json", "onnx/tokenizer.json"])
        if onnx_path is None or tok_path is None:
            raise EmbeddingError(f"model.onnx and tokenizer.json not found in {model_dir}. "
                                 "Run `teambrain download-model` first.")
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(tok_path))
        self.tokenizer.enable_truncation(max_length=self.max_tokens)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        options = ort.SessionOptions()
        options.log_severity_level = 3
        self.session = ort.InferenceSession(str(onnx_path), options, providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}
        self.batch_size = batch_size
        self.name = f"local:{model_dir.name}"

    def count_tokens(self, text: str) -> int:
        # Without truncation, so the chunker sees the real length; [CLS] and [SEP] count too.
        self.tokenizer.no_truncation()
        try:
            return len(self.tokenizer.encode(text).ids)
        finally:
            self.tokenizer.enable_truncation(max_length=self.max_tokens)

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        out = []
        for start in range(0, len(texts), self.batch_size):
            batch = self.tokenizer.encode_batch(texts[start:start + self.batch_size])
            ids = np.array([e.ids for e in batch], dtype=np.int64)
            mask = np.array([e.attention_mask for e in batch], dtype=np.int64)
            feeds = {"input_ids": ids, "attention_mask": mask,
                     "token_type_ids": np.array([e.type_ids for e in batch], dtype=np.int64)}
            feeds = {k: v for k, v in feeds.items() if k in self.input_names}
            token_vectors = self.session.run(None, feeds)[0]  # (batch, tokens, 384)
            out.append(mean_pool(token_vectors, mask))
        return normalize(np.vstack(out))


def mean_pool(token_vectors: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Average the token vectors, ignoring padding (as sentence-transformers does)."""
    weights = mask[..., None].astype(np.float32)
    return (token_vectors * weights).sum(axis=1) / np.maximum(weights.sum(axis=1), 1e-9)


class OpenAIEmbedder(Embedder):
    dim = 1536
    max_tokens = 8000

    def __init__(self, model: str = "text-embedding-3-small", client: Any = None, batch_size: int = 64) -> None:
        if client is None:
            import openai

            client = openai.OpenAI()
        self.client, self.model, self.batch_size = client, model, batch_size
        self.name = f"openai:{model}"

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            try:
                response = self.client.embeddings.create(model=self.model, input=batch)
            except Exception as exc:
                raise EmbeddingError(f"OpenAI embeddings request failed: {exc}") from exc
            items = sorted(response.data, key=lambda d: d.index)
            if len(items) != len(batch):
                raise EmbeddingError("OpenAI returned a different number of embeddings than texts sent")
            vectors += [item.embedding for item in items]
        result = normalize(np.array(vectors, dtype=np.float32))
        self.dim = result.shape[1]
        return result


def _first_existing(base: Path, names: list[str]) -> Path | None:
    return next((base / n for n in names if (base / n).is_file()), None)


def download_model(model_dir: Path, repo_id: str = HF_REPO) -> Path:
    """Download the ONNX model and tokenizer from the Hugging Face Hub into model_dir."""
    from huggingface_hub import hf_hub_download

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    for target, remote in HF_FILES.items():
        if (model_dir / target).is_file():
            continue
        cached = Path(hf_hub_download(repo_id=repo_id, filename=remote))
        (model_dir / target).write_bytes(cached.read_bytes())
    return model_dir


def make_embedder(kind: str, model_dir: Path, openai_model: str = "text-embedding-3-small",
                  auto_download: bool = True) -> Embedder | None:
    """Build the configured embedder. Returns None (keyword search only) when embeddings are off or the
    local model cannot be loaded, so the rest of TeamBrain keeps working."""
    kind = (kind or "off").strip().lower()
    if kind == "off":
        return None
    if kind == "openai":
        return OpenAIEmbedder(openai_model)
    if kind != "local":
        raise ValueError(f"Unknown embeddings setting '{kind}'. Use local, openai or off.")
    try:
        if auto_download and _first_existing(Path(model_dir), ["model.onnx", "onnx/model.onnx"]) is None:
            log.warning("Downloading %s from the Hugging Face Hub to %s", HF_REPO, model_dir)
            download_model(model_dir)
        return MiniLMEmbedder(model_dir)
    except Exception as exc:
        log.warning("Semantic search is off, using keyword search only: %s", exc)
        return None
