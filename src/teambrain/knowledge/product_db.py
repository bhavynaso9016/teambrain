"""Product data (parts and change requests) in an in-memory SQLite database."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from pathlib import Path

PART_NO_RE = re.compile(r"^PN-\d{5}$")
CR_ID_RE = re.compile(r"^CR-\d{4}-\d{3}$")
RELEASE_STATES = ("draft", "in_review", "released", "obsolete")
CR_STATES = ("open", "in_review", "approved", "rejected")
_STOP_WORDS = {
    "the", "and", "for", "which", "what", "parts", "part", "are", "with", "from", "that", "this", "all",
    "show", "list", "does", "have", "has", "our", "any", "who", "how", "many", "there", "use", "used",
}


class ProductDataError(ValueError):
    """Raised for invalid queries or unknown ids."""


class ProductDB:
    def __init__(self, data_file: Path) -> None:
        data_file = Path(data_file)
        if not data_file.is_file():
            raise ProductDataError(f"Product data file not found: {data_file}")
        data = json.loads(data_file.read_text(encoding="utf-8"))
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(
            """
            CREATE TABLE parts (
                part_no TEXT PRIMARY KEY, name TEXT NOT NULL, system TEXT, module TEXT,
                variants TEXT, release_status TEXT, owner_team TEXT, supplier TEXT,
                material TEXT, weight_g INTEGER, last_change TEXT);
            CREATE TABLE change_requests (
                cr_id TEXT PRIMARY KEY, part_no TEXT REFERENCES parts(part_no), title TEXT,
                status TEXT, reason TEXT, created TEXT, due TEXT);
            """
        )
        for p in data.get("parts", []):
            self.conn.execute(
                "INSERT INTO parts VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (p["part_no"], p["name"], p.get("system"), p.get("module"), ",".join(p.get("variants", [])),
                 p.get("release_status"), p.get("owner_team"), p.get("supplier"), p.get("material"),
                 p.get("weight_g"), p.get("last_change")),
            )
        for c in data.get("change_requests", []):
            self.conn.execute(
                "INSERT INTO change_requests VALUES (?,?,?,?,?,?,?)",
                (c["cr_id"], c["part_no"], c["title"], c["status"], c.get("reason"), c.get("created"),
                 c.get("due")),
            )
        self.conn.commit()

    def _rows(self, sql: str, params: tuple = ()) -> list[dict]:
        with self._lock:
            rows = self.conn.execute(sql, params).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            if "variants" in item:
                item["variants"] = [v for v in (item["variants"] or "").split(",") if v]
            result.append(item)
        return result

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    def get_part(self, part_no: str) -> dict:
        part_no = (part_no or "").strip().upper()
        if not PART_NO_RE.match(part_no):
            raise ProductDataError("Part number must look like PN-12345")
        rows = self._rows("SELECT * FROM parts WHERE part_no = ?", (part_no,))
        if not rows:
            raise ProductDataError(f"Part {part_no} not found")
        part = rows[0]
        part["change_requests"] = self.list_change_requests(part_no=part_no)
        return part

    def search_parts(self, query: str = "", system: str | None = None, release_status: str | None = None,
                     limit: int = 10) -> list[dict]:
        if release_status and release_status not in RELEASE_STATES:
            raise ProductDataError(f"release_status must be one of {', '.join(RELEASE_STATES)}")
        sql = "SELECT * FROM parts WHERE 1=1"
        params: list[str | int] = []
        words = [w for w in re.findall(r"[\w-]+", (query or "").lower()) if len(w) > 2 and w not in _STOP_WORDS]
        if words:
            sql += " AND (" + " OR ".join(
                ["lower(name || ' ' || module || ' ' || system || ' ' || material) LIKE ?"] * len(words)) + ")"
            params += [f"%{w}%" for w in words]
        if system:
            sql += " AND lower(system) = ?"
            params.append(system.lower())
        if release_status:
            sql += " AND release_status = ?"
            params.append(release_status)
        sql += " ORDER BY part_no LIMIT ?"
        params.append(max(1, min(int(limit), 50)))
        return self._rows(sql, tuple(params))

    def list_change_requests(self, status: str | None = None, part_no: str | None = None) -> list[dict]:
        if status and status not in CR_STATES:
            raise ProductDataError(f"status must be one of {', '.join(CR_STATES)}")
        sql = ("SELECT c.*, p.name AS part_name FROM change_requests c "
               "JOIN parts p ON p.part_no = c.part_no WHERE 1=1")
        params: list = []
        if status:
            sql += " AND c.status = ?"
            params.append(status)
        if part_no:
            part_no = part_no.strip().upper()
            if not PART_NO_RE.match(part_no):
                raise ProductDataError("Part number must look like PN-12345")
            sql += " AND c.part_no = ?"
            params.append(part_no)
        sql += " ORDER BY c.cr_id"
        return self._rows(sql, tuple(params))

    def get_change_request(self, cr_id: str) -> dict:
        cr_id = (cr_id or "").strip().upper()
        if not CR_ID_RE.match(cr_id):
            raise ProductDataError("Change request id must look like CR-2026-031")
        rows = self._rows("SELECT c.*, p.name AS part_name FROM change_requests c "
                          "JOIN parts p ON p.part_no = c.part_no WHERE c.cr_id = ?", (cr_id,))
        if not rows:
            raise ProductDataError(f"Change request {cr_id} not found")
        return rows[0]
