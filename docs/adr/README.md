# Architecture decision records

Short records of the decisions that shape TeamBrain: the context, what was decided, what it costs and when
to revisit it. New decisions get the next number; a replaced decision is marked "Superseded by".

| No. | Decision | Status |
| --- | --- | --- |
| [0001](0001-agents-over-a2a-data-over-mcp.md) | Agents talk A2A, data access goes through one MCP server | Accepted (0.1) |
| [0002](0002-offline-provider.md) | A rule-based offline LLM provider that uses the same protocols | Accepted (0.1) |
| [0003](0003-onnx-embeddings-without-pytorch.md) | Local embeddings with ONNX Runtime and HF tokenizers, no PyTorch | Accepted (0.2) |
| [0004](0004-exact-faiss-index.md) | Exact FAISS index in process instead of a vector database service | Accepted (0.2) |
| [0005](0005-notes-folder-as-source-of-truth.md) | The notes folder is the source of truth; lazy, incremental sync | Accepted (0.3) |
| [0006](0006-claim-check-flags-instead-of-blocking.md) | Claim check by values and similarity; it flags, it does not block | Accepted (0.2) |
