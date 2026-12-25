"""Settings read from environment variables (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROVIDERS = ("offline", "openai")
EMBEDDINGS = ("local", "openai", "off")


def load_dotenv(path: Path) -> None:
    """Load KEY=VALUE lines from a .env file without overriding existing variables."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")
        if value:
            os.environ.setdefault(key.strip(), value)


def _path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    if not value:
        return default
    p = Path(value)
    return p if p.is_absolute() else (Path.cwd() / p)


def _interval(value: str) -> float | None:
    value = value.strip().lower()
    if value in ("", "off", "none", "false"):
        return None
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"TEAMBRAIN_SYNC_INTERVAL must be a number of seconds or 'off', got '{value}'") from exc


@dataclass
class Settings:
    provider: str = "offline"
    openai_model: str = "gpt-5.5"
    notes_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "notes")
    product_data: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "product_data.json")
    mcp_url: str = "http://127.0.0.1:8000/mcp"
    knowledge_url: str = "http://127.0.0.1:8001"
    product_url: str = "http://127.0.0.1:8002"
    coordinator_url: str = "http://127.0.0.1:8080"
    mcp_token: str | None = None
    # Semantic search. The dataclass default is "off" so code that builds Settings directly (tests) never
    # downloads a model; from_env() defaults to "local".
    embeddings: str = "off"
    embed_model_dir: Path = field(default_factory=lambda: PROJECT_ROOT / ".models" / "all-MiniLM-L6-v2")
    openai_embed_model: str = "text-embedding-3-small"
    index_dir: Path | None = None
    claim_threshold: float = 0.6
    # Seconds between checks of the notes folder for outside edits; None turns auto-sync off.
    # The dataclass default is off so tests stay deterministic; from_env() defaults to 2 seconds.
    sync_interval: float | None = None

    def __post_init__(self) -> None:
        if self.provider not in PROVIDERS:
            raise ValueError(f"Unknown LLM provider '{self.provider}'. Use one of: {', '.join(PROVIDERS)}")
        if self.embeddings not in EMBEDDINGS:
            raise ValueError(f"Unknown embeddings setting '{self.embeddings}'. Use one of: {', '.join(EMBEDDINGS)}")
        if not 0.0 < self.claim_threshold < 1.0:
            raise ValueError("TEAMBRAIN_CLAIM_THRESHOLD must be between 0 and 1")
        if self.sync_interval is not None and self.sync_interval < 0:
            raise ValueError("TEAMBRAIN_SYNC_INTERVAL must be 0 or more seconds, or 'off'")

    @classmethod
    def from_env(cls) -> Settings:
        env = os.environ.get
        return cls(
            provider=env("TEAMBRAIN_LLM_PROVIDER", "offline").strip().lower(),
            openai_model=env("TEAMBRAIN_OPENAI_MODEL", "gpt-5.5"),
            notes_dir=_path("TEAMBRAIN_NOTES_DIR", PROJECT_ROOT / "data" / "notes"),
            product_data=_path("TEAMBRAIN_PRODUCT_DATA", PROJECT_ROOT / "data" / "product_data.json"),
            mcp_url=env("TEAMBRAIN_MCP_URL", "http://127.0.0.1:8000/mcp"),
            knowledge_url=env("TEAMBRAIN_KNOWLEDGE_URL", "http://127.0.0.1:8001"),
            product_url=env("TEAMBRAIN_PRODUCT_URL", "http://127.0.0.1:8002"),
            coordinator_url=env("TEAMBRAIN_COORDINATOR_URL", "http://127.0.0.1:8080"),
            mcp_token=env("TEAMBRAIN_MCP_TOKEN") or None,
            embeddings=env("TEAMBRAIN_EMBEDDINGS", "local").strip().lower(),
            embed_model_dir=_path("TEAMBRAIN_EMBED_MODEL_DIR", PROJECT_ROOT / ".models" / "all-MiniLM-L6-v2"),
            openai_embed_model=env("TEAMBRAIN_OPENAI_EMBED_MODEL", "text-embedding-3-small"),
            index_dir=_path("TEAMBRAIN_INDEX_DIR", PROJECT_ROOT / ".index"),
            claim_threshold=float(env("TEAMBRAIN_CLAIM_THRESHOLD", "0.6")),
            sync_interval=_interval(env("TEAMBRAIN_SYNC_INTERVAL", "2")),
        )
