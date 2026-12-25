# 0004 - Exact FAISS index in process instead of a vector database service

**Status:** accepted (0.2)

## Context
A team second brain holds hundreds to a few thousand notes, so tens of thousands of chunks at most. A
vector database service (Qdrant, Chroma server, pgvector) would add a container, a schema and backups.

## Decision
Keep chunk vectors in a FAISS `IndexFlatIP` (exact inner product on normalised vectors = cosine similarity)
inside the MCP server process and save it to disk next to the chunk hashes.

## Consequences
- Exact results, no extra service, millisecond searches at this size.
- Memory grows linearly with the number of chunks, and only one process owns the index.
- Revisit above roughly 100k chunks or when several MCP server instances must share one index: then an
  approximate index (HNSW/IVF) or a vector database becomes worth its cost.
