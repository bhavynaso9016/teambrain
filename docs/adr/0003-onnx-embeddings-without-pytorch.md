# 0003 - Local embeddings with ONNX Runtime and HF tokenizers, no PyTorch

**Status:** accepted (0.2)

## Context
Semantic search needs a sentence embedding model that runs locally (no data leaves the machine) and installs
quickly. `sentence-transformers` pulls in PyTorch, which is a much larger install than the rest of the
project together.

## Decision
Run `sentence-transformers/all-MiniLM-L6-v2` as an ONNX export with ONNX Runtime and the Hugging Face
`tokenizers` library, and implement mean pooling and L2 normalisation in NumPy. The OpenAI embeddings API is
the alternative behind the same `Embedder` interface.

## Consequences
- Small install, CPU only, about 90 MB model download.
- Pooling is our code, so it is tested against the known sentence-transformers similarity of a reference
  sentence pair (0.755) in `tests/test_real_model.py`.
- Only models with an ONNX export and a `tokenizer.json` can be used without extra work.
