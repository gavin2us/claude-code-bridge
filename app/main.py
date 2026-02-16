from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .auth import ClaudeOAuthAuthenticator
from .config import load_settings
from .manager import (
    ConcurrentSessionLimitError,
    PermissionRequestNotFoundError,
    PermissionRequestNotPendingError,
    SessionClosedError,
    SessionManager,
    SessionNotFoundError,
)
from .schemas import (
    CreateSessionRequest,
    MessageRequest,
    MessageResponse,
    PermissionDecisionRequest,
    PermissionRecord,
    PermissionsResponse,
    ResumeSessionRequest,
    SessionConfigModel,
    SessionConfigPatchModel,
    SessionSnapshot,
    SubagentRecord,
)
from .store import SQLiteStore, utc_now_iso

http_bearer = HTTPBearer(auto_error=False)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = load_settings()
    store = SQLiteStore(settings.db_path)
    manager = SessionManager(store=store, settings=settings)
    authenticator = ClaudeOAuthAuthenticator(settings.claude_credentials_path)

    app.state.settings = settings
    app.state.store = store
    app.state.manager = manager
    app.state.authenticator = authenticator

    try:
        yield
    finally:
        await manager.shutdown()


app = FastAPI(
    title="Claude Code Bridge",
    version="0.1.0",
    lifespan=lifespan,
)


def get_manager(request: Request) -> SessionManager:
    return request.app.state.manager


async def require_auth(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(http_bearer),
) -> None:
    token = credentials.credentials if credentials else None
    authenticator: ClaudeOAuthAuthenticator = request.app.state.authenticator

    if not authenticator.validate(token):
        raise HTTPException(status_code=401, detail="Unauthorized")


def _to_session_snapshot(payload: dict[str, Any]) -> SessionSnapshot:
    return SessionSnapshot.model_validate(payload)


def _raise_http_for_error(exc: Exception) -> None:
    if isinstance(exc, SessionNotFoundError):
        raise HTTPException(status_code=404, detail="Session not found") from exc
    if isinstance(exc, SessionClosedError):
        raise HTTPException(status_code=409, detail="Session is closed") from exc
    if isinstance(exc, ConcurrentSessionLimitError):
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    if isinstance(exc, PermissionRequestNotFoundError):
        raise HTTPException(status_code=404, detail="Permission request not found") from exc
    if isinstance(exc, PermissionRequestNotPendingError):
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if isinstance(exc, ValueError):
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    raise exc


@app.post("/sessions", response_model=SessionSnapshot)
async def create_session(
    payload: CreateSessionRequest,
    _: None = Depends(require_auth),
    manager: SessionManager = Depends(get_manager),
) -> SessionSnapshot:
    config = (payload.config or SessionConfigModel()).model_dump(
        mode="python", exclude_none=True
    )

    try:
        snapshot = await manager.create_session(
            config=config,
            resume=payload.resume,
            fork_session=payload.fork_session,
        )
    except Exception as exc:  # noqa: BLE001
        _raise_http_for_error(exc)

    return _to_session_snapshot(snapshot)


@app.get("/sessions", response_model=list[SessionSnapshot])
async def list_sessions(
    _: None = Depends(require_auth),
    manager: SessionManager = Depends(get_manager),
) -> list[SessionSnapshot]:
    return [_to_session_snapshot(item) for item in manager.list_sessions()]


@app.get("/sessions/{session_id}", response_model=SessionSnapshot)
async def get_session(
    session_id: str,
    _: None = Depends(require_auth),
    manager: SessionManager = Depends(get_manager),
) -> SessionSnapshot:
    try:
        snapshot = manager.get_session_snapshot(session_id)
    except Exception as exc:  # noqa: BLE001
        _raise_http_for_error(exc)
    return _to_session_snapshot(snapshot)


@app.delete("/sessions/{session_id}", response_model=SessionSnapshot)
async def close_session(
    session_id: str,
    _: None = Depends(require_auth),
    manager: SessionManager = Depends(get_manager),
) -> SessionSnapshot:
    try:
        snapshot = await manager.close_session(session_id)
    except Exception as exc:  # noqa: BLE001
        _raise_http_for_error(exc)
    return _to_session_snapshot(snapshot)


@app.post("/sessions/{session_id}/message", response_model=MessageResponse)
async def send_message(
    session_id: str,
    payload: MessageRequest,
    _: None = Depends(require_auth),
    manager: SessionManager = Depends(get_manager),
) -> MessageResponse:
    try:
        events = await manager.send_message(session_id, payload.content)
        snapshot = manager.get_session_snapshot(session_id)
    except Exception as exc:  # noqa: BLE001
        _raise_http_for_error(exc)

    return MessageResponse(
        session=SessionSnapshot.model_validate(snapshot),
        events=events,
    )


@app.post("/sessions/{session_id}/resume", response_model=SessionSnapshot)
async def resume_session(
    session_id: str,
    payload: ResumeSessionRequest,
    _: None = Depends(require_auth),
    manager: SessionManager = Depends(get_manager),
) -> SessionSnapshot:
    try:
        snapshot = await manager.resume_session(session_id, payload.resume)
    except Exception as exc:  # noqa: BLE001
        _raise_http_for_error(exc)
    return _to_session_snapshot(snapshot)


@app.get("/sessions/{session_id}/permissions", response_model=PermissionsResponse)
async def list_permissions(
    session_id: str,
    _: None = Depends(require_auth),
    manager: SessionManager = Depends(get_manager),
) -> PermissionsResponse:
    try:
        pending = manager.list_pending_permissions(session_id)
    except Exception as exc:  # noqa: BLE001
        _raise_http_for_error(exc)

    records = [PermissionRecord.model_validate(item) for item in pending]
    return PermissionsResponse(session_id=session_id, pending=records)


@app.get("/sessions/{session_id}/subagents", response_model=list[SubagentRecord])
async def list_subagents(
    session_id: str,
    _: None = Depends(require_auth),
    manager: SessionManager = Depends(get_manager),
) -> list[SubagentRecord]:
    try:
        subagents = manager.list_subagents(session_id)
    except Exception as exc:  # noqa: BLE001
        _raise_http_for_error(exc)
    return [SubagentRecord.model_validate(item) for item in subagents]


@app.post(
    "/sessions/{session_id}/permissions/{permission_id}",
    response_model=PermissionRecord,
)
async def resolve_permission(
    session_id: str,
    permission_id: str,
    payload: PermissionDecisionRequest,
    _: None = Depends(require_auth),
    manager: SessionManager = Depends(get_manager),
) -> PermissionRecord:
    try:
        record = await manager.resolve_permission(
            session_id,
            permission_id,
            action=payload.action,
            message=payload.message,
            updated_input=payload.updated_input,
            interrupt=payload.interrupt,
        )
    except Exception as exc:  # noqa: BLE001
        _raise_http_for_error(exc)

    return PermissionRecord.model_validate(record)


@app.patch("/sessions/{session_id}/config", response_model=SessionSnapshot)
async def patch_session_config(
    session_id: str,
    payload: SessionConfigPatchModel,
    _: None = Depends(require_auth),
    manager: SessionManager = Depends(get_manager),
) -> SessionSnapshot:
    updates = payload.model_dump(mode="python", exclude_unset=True)
    if not updates:
        raise HTTPException(status_code=400, detail="No config fields to update")

    try:
        snapshot = await manager.update_config(session_id, updates)
    except Exception as exc:  # noqa: BLE001
        _raise_http_for_error(exc)

    return _to_session_snapshot(snapshot)


@app.websocket("/sessions/{session_id}/stream")
async def stream_session(websocket: WebSocket, session_id: str) -> None:
    authenticator: ClaudeOAuthAuthenticator = websocket.app.state.authenticator
    manager: SessionManager = websocket.app.state.manager

    if not await authenticator.authenticate_websocket(websocket):
        await websocket.close(code=1008, reason="Unauthorized")
        return

    try:
        runtime = manager.get_runtime(session_id)
    except SessionNotFoundError:
        await websocket.close(code=4404, reason="Session not found")
        return

    await websocket.accept()
    queue = runtime.subscribe()

    try:
        await websocket.send_json(
            {
                "type": "session_snapshot",
                "session": runtime.snapshot(),
                "timestamp": utc_now_iso(),
            }
        )

        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=25)
                await websocket.send_json(event)
            except asyncio.TimeoutError:
                await websocket.send_json(
                    {
                        "type": "ping",
                        "session_id": session_id,
                        "timestamp": utc_now_iso(),
                    }
                )
    except WebSocketDisconnect:
        pass
    finally:
        runtime.unsubscribe(queue)
