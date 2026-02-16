from __future__ import annotations

import asyncio
from typing import Any
from uuid import uuid4

from .config import AppSettings
from .runtime import (
    ClaudeSessionRuntime,
    PermissionRequestNotFoundError,
    PermissionRequestNotPendingError,
)
from .store import SQLiteStore


class SessionNotFoundError(KeyError):
    pass


class ConcurrentSessionLimitError(RuntimeError):
    pass


class SessionClosedError(RuntimeError):
    pass


class SessionManager:
    def __init__(self, *, store: SQLiteStore, settings: AppSettings):
        self._store = store
        self._settings = settings
        self._sessions: dict[str, ClaudeSessionRuntime] = {}
        self._active_session_ids: set[str] = set()
        self._slot_lock = asyncio.Lock()

        self._load_from_store()

    def _load_from_store(self) -> None:
        rows = self._store.list_sessions()
        for row in rows:
            status = row["status"]
            if status in {"running", "busy", "waiting_permission"}:
                updated = self._store.update_session(row["id"], status="created")
                if updated is not None:
                    row = updated

            runtime = ClaudeSessionRuntime(
                session_id=row["id"],
                config=row["config"],
                store=self._store,
                settings=self._settings,
                status=row["status"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                latest_claude_session_id=row["latest_claude_session_id"],
                last_error=row["last_error"],
            )
            self._sessions[row["id"]] = runtime

    def list_sessions(self) -> list[dict[str, Any]]:
        snapshots = [runtime.snapshot() for runtime in self._sessions.values()]
        return sorted(snapshots, key=lambda item: item["created_at"])

    def get_runtime(self, session_id: str) -> ClaudeSessionRuntime:
        runtime = self._sessions.get(session_id)
        if runtime is None:
            raise SessionNotFoundError(session_id)
        return runtime

    def get_session_snapshot(self, session_id: str) -> dict[str, Any]:
        return self.get_runtime(session_id).snapshot()

    async def create_session(
        self,
        config: dict[str, Any],
        *,
        resume: str | None,
        fork_session: str | None = None,
    ) -> dict[str, Any]:
        if resume and fork_session:
            raise ValueError("resume and fork_session cannot both be set")

        effective_config = dict(config)
        effective_resume = resume
        source_session_id: str | None = None
        source_claude_session_id: str | None = None

        if fork_session:
            source_runtime = self.get_runtime(fork_session)
            source_claude_session_id = source_runtime.latest_claude_session_id
            if not source_claude_session_id:
                raise ValueError(
                    "fork source session has no Claude session id yet; send at least one message first"
                )
            source_session_id = source_runtime.session_id
            effective_resume = source_claude_session_id
            effective_config["fork_session"] = True

        session_id = uuid4().hex
        await self._reserve_slot(session_id)

        row = self._store.create_session(
            session_id=session_id,
            config=effective_config,
            status="created",
        )
        runtime = ClaudeSessionRuntime(
            session_id=row["id"],
            config=row["config"],
            store=self._store,
            settings=self._settings,
            status=row["status"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            latest_claude_session_id=row["latest_claude_session_id"],
            last_error=row["last_error"],
        )
        self._sessions[row["id"]] = runtime

        try:
            await runtime.start(resume=effective_resume)
            if source_session_id and source_claude_session_id:
                await runtime.publish_forked_event(
                    source_session_id=source_session_id,
                    source_claude_session_id=source_claude_session_id,
                )
        except Exception:
            await self._release_slot(session_id)
            raise

        return runtime.snapshot()

    async def send_message(self, session_id: str, content: str) -> list[dict[str, Any]]:
        runtime = await self._ensure_started(session_id)
        return await runtime.send_message(content)

    async def resume_session(
        self,
        session_id: str,
        resume: str | None,
    ) -> dict[str, Any]:
        runtime = self.get_runtime(session_id)

        if runtime.status == "closed":
            raise SessionClosedError(session_id)

        resume_id = resume or runtime.latest_claude_session_id
        if not resume_id:
            raise ValueError("resume id is required for this session")

        if runtime.is_active():
            await runtime.resume(resume_id)
        else:
            await self._ensure_started(session_id, resume=resume_id)

        return runtime.snapshot()

    async def update_config(
        self,
        session_id: str,
        updates: dict[str, Any],
    ) -> dict[str, Any]:
        runtime = self.get_runtime(session_id)
        if runtime.status == "closed":
            raise SessionClosedError(session_id)

        await runtime.update_config(updates)
        return runtime.snapshot()

    async def close_session(self, session_id: str) -> dict[str, Any]:
        runtime = self.get_runtime(session_id)
        await runtime.close(close_status="closed")
        await self._release_slot(session_id)
        return runtime.snapshot()

    def list_pending_permissions(self, session_id: str) -> list[dict[str, Any]]:
        runtime = self.get_runtime(session_id)
        return runtime.list_pending_permissions()

    def list_subagents(self, session_id: str) -> list[dict[str, Any]]:
        runtime = self.get_runtime(session_id)
        return runtime.list_subagents()

    async def resolve_permission(
        self,
        session_id: str,
        permission_id: str,
        *,
        action: str,
        message: str | None,
        updated_input: dict[str, Any] | None,
        interrupt: bool,
    ) -> dict[str, Any]:
        runtime = self.get_runtime(session_id)
        return await runtime.resolve_permission(
            permission_id,
            action=action,
            message=message,
            updated_input=updated_input,
            interrupt=interrupt,
        )

    async def shutdown(self) -> None:
        session_ids = [sid for sid in self._active_session_ids]
        for session_id in session_ids:
            runtime = self._sessions.get(session_id)
            if runtime is None:
                continue
            try:
                await runtime.close(close_status="created")
            finally:
                await self._release_slot(session_id)
        self._store.close()

    async def _ensure_started(
        self,
        session_id: str,
        *,
        resume: str | None = None,
    ) -> ClaudeSessionRuntime:
        runtime = self.get_runtime(session_id)
        if runtime.status == "closed":
            raise SessionClosedError(session_id)

        if runtime.is_active():
            if resume is not None:
                await runtime.resume(resume)
            return runtime

        reserved = await self._reserve_slot(session_id, allow_existing=True)
        try:
            if resume is not None:
                await runtime.start(resume=resume)
            else:
                await runtime.start(resume=None)
        except Exception:
            if reserved:
                await self._release_slot(session_id)
            raise

        return runtime

    async def _reserve_slot(self, session_id: str, *, allow_existing: bool = False) -> bool:
        async with self._slot_lock:
            if session_id in self._active_session_ids:
                if allow_existing:
                    return False
                raise RuntimeError(f"session {session_id} already active")

            if len(self._active_session_ids) >= self._settings.max_concurrent_sessions:
                raise ConcurrentSessionLimitError(
                    f"max concurrent Claude sessions is {self._settings.max_concurrent_sessions}"
                )

            self._active_session_ids.add(session_id)
            return True

    async def _release_slot(self, session_id: str) -> None:
        async with self._slot_lock:
            self._active_session_ids.discard(session_id)


__all__ = [
    "ConcurrentSessionLimitError",
    "PermissionRequestNotFoundError",
    "PermissionRequestNotPendingError",
    "SessionClosedError",
    "SessionManager",
    "SessionNotFoundError",
]
