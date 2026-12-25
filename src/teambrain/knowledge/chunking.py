"""Split notes into chunks that fit the embedding model.

Notes are split at Markdown headings first, then paragraphs are packed into chunks of at most
`max_tokens` tokens (counted with the embedder's tokenizer). A paragraph that is too long on its own is
split at sentence ends. Each chunk starts with the note title and section heading, so a chunk still makes
sense when it is retrieved on its own.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

HEADING_RE = re.compile(r"^#{1,6}\s+(.*)$")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

CountTokens = Callable[[str], int]


@dataclass(frozen=True)
class Chunk:
    id: str          # "<note id>#<n>"
    note_id: str
    heading: str
    text: str        # text that is embedded: "<title> - <heading>: <content>"
    content: str     # the content without the title prefix (shown as snippet)


def _sections(body: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, list[str]]] = [("", [])]
    for line in body.splitlines():
        match = HEADING_RE.match(line.strip())
        if match:
            sections.append((match.group(1).strip(), []))
        else:
            sections[-1][1].append(line)
    return [(h, "\n".join(lines).strip()) for h, lines in sections if "\n".join(lines).strip()]


def _paragraphs(text: str) -> list[str]:
    return [" ".join(p.split()) for p in re.split(r"\n\s*\n", text) if p.strip()]


def _pack(pieces: list[str], prefix: str, count: CountTokens, max_tokens: int) -> list[str]:
    """Greedily join pieces while prefix + text stays within max_tokens."""
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current} {piece}".strip()
        if current and count(f"{prefix}{candidate}") > max_tokens:
            chunks.append(current)
            current = piece
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def chunk_note(note_id: str, title: str, body: str, count: CountTokens, max_tokens: int = 200) -> list[Chunk]:
    if max_tokens < 32:
        raise ValueError("max_tokens must be at least 32")
    chunks: list[Chunk] = []
    for heading, text in _sections(body) or [("", title)]:
        prefix = f"{title} - {heading}: " if heading else f"{title}: "
        pieces: list[str] = []
        for para in _paragraphs(text):
            if count(prefix + para) <= max_tokens:
                pieces.append(para)
            else:  # a long paragraph is split into sentences (a very long sentence stays one chunk)
                pieces += [s for s in SENTENCE_RE.split(para) if s]
        for content in _pack(pieces, prefix, count, max_tokens):
            chunks.append(Chunk(f"{note_id}#{len(chunks)}", note_id, heading, prefix + content, content))
    return chunks
