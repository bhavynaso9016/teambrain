"""Data passed between agents."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

CITATION_RE = re.compile(r"\[(note|part|cr):([A-Za-z0-9_.\-]+)\]")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")
MIN_CLAIM_WORDS = 6


@dataclass
class AgentAnswer:
    """What a specialist returns: the answer text, the source ids it saw and its tool calls."""

    text: str
    sources: list[str] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    claims: list[dict[str, Any]] = field(default_factory=list)

    def to_data(self) -> dict[str, Any]:
        return {"sources": self.sources, "tool_calls": self.tool_calls, "claims": self.claims}


@dataclass
class AgentReply:
    """The coordinator's view of one delegated task."""

    agent: str
    question: str
    ok: bool
    text: str = ""
    sources: list[str] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    claims: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    latency_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def citations_in(text: str) -> list[str]:
    """Citations like [note:abc] or [part:PN-10021] in order of appearance, without duplicates."""
    return list(dict.fromkeys(f"{kind}:{ident}" for kind, ident in CITATION_RE.findall(text)))


def extract_claims(text: str) -> list[dict[str, Any]]:
    """Statements that cite notes: [{"text": sentence, "note_ids": [...]}].

    A citation covers the text between the previous citation and itself, so in
    "A is true. B is true [note:x]." both sentences are checked against note x. Several citations in a
    row cover the same text. Very short pieces (lists of titles, headings) are skipped."""
    claims: list[dict[str, Any]] = []
    position, pending = 0, []
    matches = list(CITATION_RE.finditer(text))
    for i, match in enumerate(matches):
        if match.group(1) == "note":
            pending.append(match.group(2))
        nxt = matches[i + 1] if i + 1 < len(matches) else None
        if nxt is not None and not text[match.end():nxt.start()].strip(" ,;"):
            continue  # the next citation belongs to the same statement
        segment, position = CITATION_RE.sub(" ", text[position:match.start()]), match.end()
        note_ids, pending = list(dict.fromkeys(pending)), []
        if not note_ids:
            continue
        for sentence in SENTENCE_END.split(segment):
            sentence = " ".join(sentence.split()).strip(" ;,")
            if len(sentence.split()) >= MIN_CLAIM_WORDS:
                claims.append({"text": sentence, "note_ids": note_ids})
    return claims
