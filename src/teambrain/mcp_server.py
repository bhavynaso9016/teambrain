"""MCP server that exposes the team second brain and the product data as tools.

Any MCP client can use it: the TeamBrain agents, a desktop assistant or an IDE.
Run it over Streamable HTTP (remote, shared by the team) or stdio (local).
"""

from __future__ import annotations

import hmac
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, Field
from starlette.applications import Starlette
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

from teambrain import __version__
from teambrain.config import Settings
from teambrain.knowledge.product_db import ProductDataError, ProductDB
from teambrain.knowledge.store import NoteError, NoteStore, store_from_settings

INSTRUCTIONS = (
    "TeamBrain is the shared second brain of a vehicle product data management team. "
    "Use search_notes and read_note for decisions, how-tos, meeting notes and lessons learned. "
    "Use check_claims to verify that statements are supported by the notes they cite. "
    "Use get_part, search_parts and list_change_requests for part data. "
    "Use add_note to save new knowledge. Always cite note ids and part numbers."
)


@contextmanager
def _expected_errors() -> Iterator[None]:
    """Turn validation errors into MCP tool errors so the client sees the reason."""
    try:
        yield
    except (NoteError, ProductDataError) as exc:
        raise ToolError(str(exc)) from exc


class Claim(BaseModel):
    text: str = Field(max_length=2000, description="One statement from an answer")
    note_id: str = Field(max_length=120, description="Id of the note the statement cites")


def build_mcp_server(store: NoteStore, db: ProductDB) -> MCPServer:
    mcp = MCPServer("teambrain", instructions=INSTRUCTIONS, version=__version__)

    @mcp.tool()
    def search_notes(query: str, limit: int = 5,
                     mode: Literal["hybrid", "semantic", "keyword"] | None = None) -> list[dict]:
        """Search the team second brain (decisions, how-tos, meeting notes, lessons learned).

        mode: hybrid (default when embeddings are on: keyword + semantic, fused by rank), semantic
        (embedding similarity, finds paraphrases) or keyword (TF-IDF, best for exact ids).
        Returns the best matching notes with id, title, date, tags, score, the best matching passage
        as snippet and the mode that was used.
        """
        with _expected_errors():
            return store.search(query, limit, mode)

    @mcp.tool()
    def check_claims(claims: list[Claim]) -> list[dict]:
        """Check whether each statement is supported by the note it cites (hallucination check).

        A statement is flagged when it contains numbers or ids that are not in the note, or when it is not
        similar enough to any passage of the note. Returns supported, similarity and a reason per claim.
        """
        with _expected_errors():
            return store.check_claims([c.model_dump() for c in claims])

    @mcp.tool()
    def read_note(note_id: str) -> dict:
        """Read the full text of one note by its id (as returned by search_notes)."""
        with _expected_errors():
            return store.get(note_id).to_dict()

    @mcp.tool()
    def add_note(title: str, body: str, tags: list[str] | None = None, author: str = "team") -> dict:
        """Save a new note in the team second brain so that colleagues and agents can find it later."""
        with _expected_errors():
            note = store.add(title, body, tags or [], author)
        return {"id": note.id, "title": note.title, "date": note.date, "tags": note.tags}

    @mcp.tool()
    def get_part(part_no: str) -> dict:
        """Get master data for one part (format PN-12345), including its change requests."""
        with _expected_errors():
            return db.get_part(part_no)

    @mcp.tool()
    def search_parts(
        query: str = "",
        system: str | None = None,
        release_status: Literal["draft", "in_review", "released", "obsolete"] | None = None,
        limit: int = 10,
    ) -> list[dict]:
        """Search parts by words in name, module, system or material, optionally filtered by
        system (e.g. ADAS, Electrical, HV battery, Interior, Charging) and release status."""
        with _expected_errors():
            return db.search_parts(query, system, release_status, limit)

    @mcp.tool()
    def list_change_requests(
        status: Literal["open", "in_review", "approved", "rejected"] | None = None,
        part_no: str | None = None,
    ) -> list[dict]:
        """List change requests, optionally filtered by status and/or part number."""
        with _expected_errors():
            return db.list_change_requests(status, part_no)

    @mcp.tool()
    def get_change_request(cr_id: str) -> dict:
        """Get one change request by id (format CR-2026-031)."""
        with _expected_errors():
            return db.get_change_request(cr_id)

    @mcp.resource("note://{note_id}")
    def note_resource(note_id: str) -> str:
        """A note as Markdown text."""
        with _expected_errors():
            note = store.get(note_id)
        return f"# {note.title}\n\n{note.body}"

    return mcp


class BearerTokenMiddleware(BaseHTTPMiddleware):
    """Simple shared-token check for the remote MCP endpoint (optional)."""

    def __init__(self, app, token: str) -> None:
        super().__init__(app)
        self._expected = f"Bearer {token}".encode()

    async def dispatch(self, request: Request, call_next):
        given = request.headers.get("authorization", "").encode()
        if not hmac.compare_digest(given, self._expected):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        return await call_next(request)


def build_http_app(mcp: MCPServer, token: str | None = None) -> Starlette:
    app = mcp.streamable_http_app(streamable_http_path="/mcp", stateless_http=True, json_response=True)
    if token:
        app.add_middleware(BearerTokenMiddleware, token=token)
    return app


def from_settings(settings: Settings) -> MCPServer:
    return build_mcp_server(store_from_settings(settings), ProductDB(settings.product_data))


def main(transport: str = "http", host: str = "127.0.0.1", port: int = 8000) -> None:
    settings = Settings.from_env()
    mcp = from_settings(settings)
    if transport == "stdio":
        mcp.run("stdio")
        return
    import uvicorn

    uvicorn.run(build_http_app(mcp, settings.mcp_token), host=host, port=port, log_level="warning")
