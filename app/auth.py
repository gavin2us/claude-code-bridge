from __future__ import annotations

import json
import secrets
import threading
from pathlib import Path

from fastapi import WebSocket


class ClaudeOAuthAuthenticator:
    def __init__(self, credentials_path: Path):
        self._credentials_path = credentials_path
        self._lock = threading.Lock()
        self._cached_mtime: float | None = None
        self._cached_token: str | None = None

    def validate(self, token: str | None) -> bool:
        if not token:
            return False
        expected = self._current_access_token()
        if not expected:
            return False
        return secrets.compare_digest(token, expected)

    async def authenticate_websocket(self, websocket: WebSocket) -> bool:
        token = websocket.query_params.get("token")
        if token:
            return self.validate(token)

        auth_header = websocket.headers.get("authorization")
        token = extract_bearer_token(auth_header)
        return self.validate(token)

    def _current_access_token(self) -> str | None:
        if not self._credentials_path.exists():
            return None

        try:
            stat = self._credentials_path.stat()
            mtime = stat.st_mtime
        except OSError:
            return None

        with self._lock:
            if self._cached_mtime == mtime and self._cached_token:
                return self._cached_token

            try:
                data = json.loads(self._credentials_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                self._cached_mtime = mtime
                self._cached_token = None
                return None
            token = data.get("claudeAiOauth", {}).get("accessToken")
            if not token:
                self._cached_mtime = mtime
                self._cached_token = None
                return None

            self._cached_mtime = mtime
            self._cached_token = token
            return token


def extract_bearer_token(authorization_header: str | None) -> str | None:
    if not authorization_header:
        return None

    prefix = "bearer "
    if not authorization_header.lower().startswith(prefix):
        return None

    return authorization_header[len(prefix) :].strip() or None
