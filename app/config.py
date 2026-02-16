from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AppSettings:
    db_path: Path
    max_concurrent_sessions: int
    permission_timeout_seconds: int
    claude_credentials_path: Path


def load_settings() -> AppSettings:
    db_path = Path(os.getenv("BRIDGE_DB_PATH", "./data/bridge.db")).expanduser()
    max_sessions = int(os.getenv("BRIDGE_MAX_CONCURRENT_SESSIONS", "3"))
    permission_timeout = int(os.getenv("BRIDGE_PERMISSION_TIMEOUT_SECONDS", "900"))
    credentials_path = Path(
        os.getenv(
            "BRIDGE_CLAUDE_CREDENTIALS_PATH",
            str(Path.home() / ".claude" / ".credentials.json"),
        )
    ).expanduser()

    return AppSettings(
        db_path=db_path,
        max_concurrent_sessions=max_sessions,
        permission_timeout_seconds=permission_timeout,
        claude_credentials_path=credentials_path,
    )
