from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import asdict, dataclass, is_dataclass
from typing import Any, Literal
from uuid import uuid4

from claude_agent_sdk import (
    ClaudeAgentOptions,
    ClaudeSDKClient,
    HookMatcher,
    PermissionResultAllow,
    PermissionResultDeny,
    ResultMessage,
    ToolPermissionContext,
)

from .config import AppSettings
from .store import UNSET, SQLiteStore, utc_now_iso


class PermissionRequestNotFoundError(KeyError):
    pass


class PermissionRequestNotPendingError(RuntimeError):
    pass


class SessionNotConnectedError(RuntimeError):
    pass


@dataclass
class PermissionDecision:
    action: Literal["approve", "reject"]
    message: str | None = None
    updated_input: dict[str, Any] | None = None
    interrupt: bool = False


@dataclass
class SubagentState:
    agent_id: str
    agent_type: str | None
    status: Literal["running", "stopped"]
    started_at: str | None = None
    stopped_at: str | None = None
    agent_transcript_path: str | None = None
    stop_hook_active: bool | None = None


class ClaudeSessionRuntime:
    def __init__(
        self,
        *,
        session_id: str,
        config: dict[str, Any],
        store: SQLiteStore,
        settings: AppSettings,
        status: str,
        created_at: str,
        updated_at: str,
        latest_claude_session_id: str | None = None,
        last_error: str | None = None,
    ):
        self.session_id = session_id
        self._config = dict(config)
        self._store = store
        self._settings = settings

        self._status = status
        self._created_at = created_at
        self._updated_at = updated_at
        self._latest_claude_session_id = latest_claude_session_id
        self._last_error = last_error

        self._client: ClaudeSDKClient | None = None
        self._operation_lock = asyncio.Lock()
        self._lifecycle_lock = asyncio.Lock()
        self._permission_lock = asyncio.Lock()
        self._sdk_worker_lock = asyncio.Lock()

        self._sdk_worker_queue: asyncio.Queue[
            tuple[asyncio.Future[Any], Callable[[], Awaitable[Any]]] | None
        ] = asyncio.Queue()
        self._sdk_worker_task: asyncio.Task[None] | None = None

        self._permission_futures: dict[str, asyncio.Future[PermissionDecision]] = {}
        self._subscriber_queues: set[asyncio.Queue[dict[str, Any]]] = set()
        self._subagents: dict[str, SubagentState] = self._restore_subagents()

    @property
    def status(self) -> str:
        return self._status

    @property
    def latest_claude_session_id(self) -> str | None:
        return self._latest_claude_session_id

    def is_active(self) -> bool:
        return self._client is not None

    def snapshot(self) -> dict[str, Any]:
        return {
            "id": self.session_id,
            "status": self._status,
            "active": self.is_active(),
            "created_at": self._created_at,
            "updated_at": self._updated_at,
            "config": dict(self._config),
            "latest_claude_session_id": self._latest_claude_session_id,
            "last_error": self._last_error,
            "subagents": self.list_subagents(),
        }

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        self._subscriber_queues.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscriber_queues.discard(queue)

    def list_pending_permissions(self) -> list[dict[str, Any]]:
        return self._store.list_permissions(self.session_id, status="pending")

    def list_subagents(self) -> list[dict[str, Any]]:
        records = [asdict(item) for item in self._subagents.values()]
        return sorted(
            records,
            key=lambda item: ((item["started_at"] or ""), item["agent_id"]),
        )

    async def start(self, resume: str | None = None) -> None:
        async with self._lifecycle_lock:
            if self._client is not None:
                return

            try:
                options = self._build_options(resume=resume)
                client = ClaudeSDKClient(options=options)
                await self._run_sdk_operation(client.connect)
            except Exception as exc:  # noqa: BLE001
                self._persist_session(
                    status="error",
                    last_error=str(exc),
                )
                raise

            self._client = client
            self._persist_session(status="running", last_error=None)

        await self._store_and_publish(
            event_type="session_started",
            payload={
                "type": "session_started",
                "session_id": self.session_id,
                "resume": resume,
                "timestamp": utc_now_iso(),
            },
        )

    async def resume(self, resume: str) -> None:
        async with self._operation_lock:
            await self._reconnect_locked(resume=resume)

    async def close(self, close_status: str = "closed") -> None:
        async with self._operation_lock:
            await self._reject_all_pending("Session closed")
            async with self._lifecycle_lock:
                await self._disconnect_client_locked()
                await self._stop_sdk_worker_locked()
            self._persist_session(status=close_status)

        await self._store_and_publish(
            event_type="session_closed",
            payload={
                "type": "session_closed",
                "session_id": self.session_id,
                "timestamp": utc_now_iso(),
            },
        )

    async def send_message(self, content: str) -> list[dict[str, Any]]:
        async with self._operation_lock:
            client = self._client
            if client is None:
                raise SessionNotConnectedError(
                    f"session {self.session_id} is not connected"
                )

            events: list[dict[str, Any]] = []
            user_event = {
                "type": "user_message",
                "session_id": self.session_id,
                "content": content,
                "timestamp": utc_now_iso(),
            }
            events.append(user_event)
            await self._store_and_publish("user_message", user_event)

            self._persist_session(status="busy", last_error=None)

            try:
                messages = await self._run_sdk_operation(
                    lambda: self._query_and_receive(client, content)
                )
                for message in messages:
                    event = self._serialize_sdk_message(message)
                    events.append(event)
                    await self._store_and_publish("sdk_message", event)

                    if isinstance(message, ResultMessage):
                        self._persist_session(
                            latest_claude_session_id=message.session_id,
                            last_error=None,
                        )

                self._persist_session(status="running", last_error=None)
                return events

            except Exception as exc:  # noqa: BLE001
                self._persist_session(status="error", last_error=str(exc))
                error_event = {
                    "type": "session_error",
                    "session_id": self.session_id,
                    "error": str(exc),
                    "timestamp": utc_now_iso(),
                }
                await self._store_and_publish("session_error", error_event)
                raise

    async def update_config(self, updates: dict[str, Any]) -> None:
        if not updates:
            return

        async with self._operation_lock:
            model_changed = (
                "model" in updates and updates["model"] != self._config.get("model")
            )
            permission_mode_changed = (
                "permission_mode" in updates
                and updates["permission_mode"] != self._config.get("permission_mode")
            )

            reconnect_keys = {
                "max_turns",
                "max_budget_usd",
                "thinking",
                "effort",
                "cwd",
                "include_partial_messages",
                "fork_session",
                "allowed_tools",
                "disallowed_tools",
                "system_prompt",
                "settings",
            }

            self._config.update(updates)
            self._persist_session(config=self._config)

            client = self._client
            if client is None:
                return

            try:
                if any(key in updates for key in reconnect_keys):
                    await self._reconnect_locked(resume=self._latest_claude_session_id)
                    return

                if permission_mode_changed:
                    mode = self._config.get("permission_mode") or "default"
                    self._config["permission_mode"] = mode
                    self._persist_session(config=self._config)
                    await self._run_sdk_operation(
                        lambda: client.set_permission_mode(mode)
                    )

                if model_changed:
                    await self._run_sdk_operation(
                        lambda: client.set_model(self._config.get("model"))
                    )

                await self._store_and_publish(
                    event_type="session_config_updated",
                    payload={
                        "type": "session_config_updated",
                        "session_id": self.session_id,
                        "config": self._config,
                        "timestamp": utc_now_iso(),
                    },
                )
            except Exception as exc:  # noqa: BLE001
                self._persist_session(status="error", last_error=str(exc))
                raise

    async def resolve_permission(
        self,
        permission_id: str,
        *,
        action: Literal["approve", "reject"],
        message: str | None,
        updated_input: dict[str, Any] | None,
        interrupt: bool,
    ) -> dict[str, Any]:
        permission = self._store.get_permission(permission_id)
        if permission is None or permission["session_id"] != self.session_id:
            raise PermissionRequestNotFoundError(permission_id)

        if permission["status"] != "pending":
            raise PermissionRequestNotPendingError(
                f"permission {permission_id} already resolved"
            )

        async with self._permission_lock:
            future = self._permission_futures.get(permission_id)
            if future is None or future.done():
                raise PermissionRequestNotPendingError(
                    f"permission {permission_id} is not waiting for approval"
                )

            decision = {
                "action": action,
                "message": message,
                "updated_input": updated_input,
                "interrupt": interrupt,
                "resolved_at": utc_now_iso(),
            }
            status = "approved" if action == "approve" else "rejected"
            updated_permission = self._store.update_permission(
                permission_id,
                status=status,
                decision=decision,
            )
            if updated_permission is None:
                raise PermissionRequestNotFoundError(permission_id)

            future.set_result(
                PermissionDecision(
                    action=action,
                    message=message,
                    updated_input=updated_input,
                    interrupt=interrupt,
                )
            )

        await self._store_and_publish(
            event_type="permission_resolved",
            payload={
                "type": "permission_resolved",
                "session_id": self.session_id,
                "permission": updated_permission,
                "timestamp": utc_now_iso(),
            },
        )
        return updated_permission

    async def publish_forked_event(
        self,
        *,
        source_session_id: str,
        source_claude_session_id: str,
    ) -> None:
        await self._store_and_publish(
            event_type="session_forked",
            payload={
                "type": "session_forked",
                "session_id": self.session_id,
                "source_session_id": source_session_id,
                "source_claude_session_id": source_claude_session_id,
                "timestamp": utc_now_iso(),
            },
        )

    async def _reconnect_locked(self, resume: str | None) -> None:
        async with self._lifecycle_lock:
            await self._disconnect_client_locked()

            options = self._build_options(resume=resume)
            client = ClaudeSDKClient(options=options)
            await self._run_sdk_operation(client.connect)
            self._client = client
            self._persist_session(status="running", last_error=None)

        await self._store_and_publish(
            event_type="session_resumed",
            payload={
                "type": "session_resumed",
                "session_id": self.session_id,
                "resume": resume,
                "timestamp": utc_now_iso(),
            },
        )

    async def _disconnect_client_locked(self) -> None:
        client = self._client
        if client is None:
            return
        await self._run_sdk_operation(client.disconnect)
        self._client = None

    async def _query_and_receive(
        self,
        client: ClaudeSDKClient,
        content: str,
    ) -> list[Any]:
        await client.query(content, session_id=self.session_id)
        messages: list[Any] = []
        async for message in client.receive_response():
            messages.append(message)
        return messages

    async def _ensure_sdk_worker(self) -> None:
        task = self._sdk_worker_task
        if task is not None and not task.done():
            return

        async with self._sdk_worker_lock:
            task = self._sdk_worker_task
            if task is not None and not task.done():
                return
            self._sdk_worker_task = asyncio.create_task(
                self._sdk_worker_loop(),
                name=f"claude-sdk-worker-{self.session_id}",
            )

    async def _run_sdk_operation(
        self,
        operation: Callable[[], Awaitable[Any]],
    ) -> Any:
        await self._ensure_sdk_worker()
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        await self._sdk_worker_queue.put((future, operation))
        return await future

    async def _sdk_worker_loop(self) -> None:
        try:
            while True:
                item = await self._sdk_worker_queue.get()
                if item is None:
                    self._sdk_worker_queue.task_done()
                    return

                future, operation = item
                try:
                    result = await operation()
                except Exception as exc:  # noqa: BLE001
                    if not future.done():
                        future.set_exception(exc)
                else:
                    if not future.done():
                        future.set_result(result)
                finally:
                    self._sdk_worker_queue.task_done()
        except asyncio.CancelledError:
            self._fail_pending_sdk_operations(
                RuntimeError("SDK worker was cancelled")
            )
            raise

    async def _stop_sdk_worker_locked(self) -> None:
        task = self._sdk_worker_task
        if task is None:
            return

        self._sdk_worker_task = None
        if not task.done():
            await self._sdk_worker_queue.put(None)

        with suppress(asyncio.CancelledError):
            await task

    def _fail_pending_sdk_operations(self, exc: Exception) -> None:
        while True:
            try:
                item = self._sdk_worker_queue.get_nowait()
            except asyncio.QueueEmpty:
                return

            if item is None:
                self._sdk_worker_queue.task_done()
                continue

            future, _ = item
            if not future.done():
                future.set_exception(exc)
            self._sdk_worker_queue.task_done()

    def _build_options(self, resume: str | None) -> ClaudeAgentOptions:
        cfg = dict(self._config)

        options = ClaudeAgentOptions(
            model=cfg.get("model"),
            max_turns=cfg.get("max_turns"),
            max_budget_usd=cfg.get("max_budget_usd"),
            permission_mode=cfg.get("permission_mode") or "default",
            cwd=cfg.get("cwd"),
            effort=cfg.get("effort"),
            thinking=cfg.get("thinking"),
            include_partial_messages=cfg.get("include_partial_messages", True),
            fork_session=cfg.get("fork_session", False),
            allowed_tools=cfg.get("allowed_tools", []) or [],
            disallowed_tools=cfg.get("disallowed_tools", []) or [],
            system_prompt=cfg.get("system_prompt"),
            settings=cfg.get("settings"),
            resume=resume,
            can_use_tool=self._can_use_tool,
            hooks={
                "SubagentStart": [HookMatcher(hooks=[self._on_subagent_start])],
                "SubagentStop": [HookMatcher(hooks=[self._on_subagent_stop])],
            },
        )
        return options

    async def _can_use_tool(
        self,
        tool_name: str,
        input_data: dict[str, Any],
        context: ToolPermissionContext,
    ) -> PermissionResultAllow | PermissionResultDeny:
        permission_id = uuid4().hex
        future: asyncio.Future[PermissionDecision] = asyncio.get_running_loop().create_future()

        async with self._permission_lock:
            self._permission_futures[permission_id] = future

        permission_row = self._store.create_permission(
            permission_id=permission_id,
            session_id=self.session_id,
            tool_name=tool_name,
            input_payload=input_data,
            suggestions=context.suggestions,
        )

        self._persist_session(status="waiting_permission")
        await self._store_and_publish(
            event_type="permission_requested",
            payload={
                "type": "permission_requested",
                "session_id": self.session_id,
                "permission": permission_row,
                "timestamp": utc_now_iso(),
            },
        )

        try:
            decision = await asyncio.wait_for(
                future,
                timeout=self._settings.permission_timeout_seconds,
            )
        except asyncio.TimeoutError:
            decision_payload = {
                "action": "reject",
                "message": "Permission approval timed out",
                "updated_input": None,
                "interrupt": False,
                "resolved_at": utc_now_iso(),
            }
            self._set_permission_if_pending(permission_id, "timed_out", decision_payload)
            await self._store_and_publish(
                event_type="permission_timed_out",
                payload={
                    "type": "permission_timed_out",
                    "session_id": self.session_id,
                    "permission_id": permission_id,
                    "timestamp": utc_now_iso(),
                },
            )
            self._persist_session(status="busy")
            return PermissionResultDeny(message="Permission approval timed out")
        finally:
            async with self._permission_lock:
                self._permission_futures.pop(permission_id, None)

        self._persist_session(status="busy")

        if decision.action == "approve":
            decision_payload = {
                "action": "approve",
                "message": decision.message,
                "updated_input": decision.updated_input,
                "interrupt": decision.interrupt,
                "resolved_at": utc_now_iso(),
            }
            self._set_permission_if_pending(permission_id, "approved", decision_payload)
            return PermissionResultAllow(updated_input=decision.updated_input)

        decision_payload = {
            "action": "reject",
            "message": decision.message,
            "updated_input": decision.updated_input,
            "interrupt": decision.interrupt,
            "resolved_at": utc_now_iso(),
        }
        self._set_permission_if_pending(permission_id, "rejected", decision_payload)

        return PermissionResultDeny(
            message=decision.message or "Permission denied",
            interrupt=decision.interrupt,
        )

    async def _on_subagent_start(
        self,
        input_data: dict[str, Any] | None,
        _tool_use_id: str | None,
        _context: dict[str, Any],
    ) -> dict[str, Any]:
        payload = input_data or {}
        agent_id = self._to_str(payload.get("agent_id"))
        if not agent_id:
            return {"hookSpecificOutput": {"hookEventName": "SubagentStart"}}

        timestamp = utc_now_iso()
        previous = self._subagents.get(agent_id)
        self._subagents[agent_id] = SubagentState(
            agent_id=agent_id,
            agent_type=self._to_str(payload.get("agent_type"))
            or (previous.agent_type if previous else None),
            status="running",
            started_at=timestamp,
            stopped_at=None,
            agent_transcript_path=(
                previous.agent_transcript_path if previous else None
            ),
            stop_hook_active=None,
        )

        await self._store_and_publish(
            event_type="subagent_started",
            payload={
                "type": "subagent_started",
                "session_id": self.session_id,
                "agent": asdict(self._subagents[agent_id]),
                "timestamp": timestamp,
            },
        )
        return {"hookSpecificOutput": {"hookEventName": "SubagentStart"}}

    async def _on_subagent_stop(
        self,
        input_data: dict[str, Any] | None,
        _tool_use_id: str | None,
        _context: dict[str, Any],
    ) -> dict[str, Any]:
        payload = input_data or {}
        agent_id = self._to_str(payload.get("agent_id"))
        if not agent_id:
            return {}

        timestamp = utc_now_iso()
        previous = self._subagents.get(agent_id)
        self._subagents[agent_id] = SubagentState(
            agent_id=agent_id,
            agent_type=self._to_str(payload.get("agent_type"))
            or (previous.agent_type if previous else None),
            status="stopped",
            started_at=previous.started_at if previous else None,
            stopped_at=timestamp,
            agent_transcript_path=self._to_str(payload.get("agent_transcript_path"))
            or (previous.agent_transcript_path if previous else None),
            stop_hook_active=(
                payload["stop_hook_active"]
                if isinstance(payload.get("stop_hook_active"), bool)
                else (previous.stop_hook_active if previous else None)
            ),
        )

        await self._store_and_publish(
            event_type="subagent_stopped",
            payload={
                "type": "subagent_stopped",
                "session_id": self.session_id,
                "agent": asdict(self._subagents[agent_id]),
                "timestamp": timestamp,
            },
        )
        return {}

    async def _reject_all_pending(self, reason: str) -> None:
        async with self._permission_lock:
            items = list(self._permission_futures.items())
            self._permission_futures.clear()

        for permission_id, future in items:
            decision = {
                "action": "reject",
                "message": reason,
                "updated_input": None,
                "interrupt": True,
                "resolved_at": utc_now_iso(),
            }
            self._set_permission_if_pending(permission_id, "rejected", decision)
            if not future.done():
                future.set_result(
                    PermissionDecision(
                        action="reject",
                        message=reason,
                        interrupt=True,
                    )
                )

    def _set_permission_if_pending(
        self,
        permission_id: str,
        status: str,
        decision: dict[str, Any],
    ) -> None:
        existing = self._store.get_permission(permission_id)
        if existing is None or existing["status"] != "pending":
            return
        self._store.update_permission(
            permission_id,
            status=status,
            decision=decision,
        )

    def _restore_subagents(self) -> dict[str, SubagentState]:
        states: dict[str, SubagentState] = {}
        events = self._store.list_events(
            self.session_id,
            event_types=["subagent_started", "subagent_stopped"],
        )
        for event in events:
            payload = event.get("payload")
            if not isinstance(payload, dict):
                continue

            agent_payload = payload.get("agent")
            if not isinstance(agent_payload, dict):
                agent_payload = {}

            agent_id = self._to_str(agent_payload.get("agent_id")) or self._to_str(
                payload.get("agent_id")
            )
            if not agent_id:
                continue

            previous = states.get(agent_id)
            status = self._to_str(agent_payload.get("status"))
            if status not in {"running", "stopped"}:
                status = (
                    "running"
                    if payload.get("type") == "subagent_started"
                    else "stopped"
                )

            started_at = self._to_str(agent_payload.get("started_at"))
            stopped_at = self._to_str(agent_payload.get("stopped_at"))
            if started_at is None and previous is not None:
                started_at = previous.started_at
            if stopped_at is None and previous is not None:
                stopped_at = previous.stopped_at

            if status == "running":
                stopped_at = None
                if started_at is None:
                    started_at = self._to_str(payload.get("timestamp"))
            elif stopped_at is None:
                stopped_at = self._to_str(payload.get("timestamp"))

            agent_type = self._to_str(agent_payload.get("agent_type"))
            if agent_type is None and previous is not None:
                agent_type = previous.agent_type

            transcript = self._to_str(agent_payload.get("agent_transcript_path"))
            if transcript is None and previous is not None:
                transcript = previous.agent_transcript_path

            stop_hook_active = agent_payload.get("stop_hook_active")
            if not isinstance(stop_hook_active, bool):
                stop_hook_active = previous.stop_hook_active if previous else None

            states[agent_id] = SubagentState(
                agent_id=agent_id,
                agent_type=agent_type,
                status=status,
                started_at=started_at,
                stopped_at=stopped_at,
                agent_transcript_path=transcript,
                stop_hook_active=stop_hook_active,
            )

        return states

    @staticmethod
    def _to_str(value: object) -> str | None:
        if isinstance(value, str):
            return value
        return None

    async def _store_and_publish(self, event_type: str, payload: dict[str, Any]) -> None:
        self._store.append_event(self.session_id, event_type, payload)
        await self._publish(payload)

    async def _publish(self, payload: dict[str, Any]) -> None:
        stale: list[asyncio.Queue[dict[str, Any]]] = []
        for queue in list(self._subscriber_queues):
            try:
                queue.put_nowait(payload)
            except asyncio.QueueFull:
                try:
                    _ = queue.get_nowait()
                    queue.put_nowait(payload)
                except Exception:  # noqa: BLE001
                    stale.append(queue)

        for queue in stale:
            self._subscriber_queues.discard(queue)

    def _serialize_sdk_message(self, message: Any) -> dict[str, Any]:
        payload = asdict(message) if is_dataclass(message) else {"repr": repr(message)}
        return {
            "type": "sdk_message",
            "session_id": self.session_id,
            "message_type": message.__class__.__name__,
            "payload": payload,
            "timestamp": utc_now_iso(),
        }

    def _persist_session(
        self,
        *,
        status: str | object = UNSET,
        config: dict[str, Any] | object = UNSET,
        latest_claude_session_id: str | None | object = UNSET,
        last_error: str | None | object = UNSET,
    ) -> None:
        updated = self._store.update_session(
            self.session_id,
            status=status,
            config=config,
            latest_claude_session_id=latest_claude_session_id,
            last_error=last_error,
        )
        if updated is None:
            return

        self._status = updated["status"]
        self._config = dict(updated["config"])
        self._latest_claude_session_id = updated["latest_claude_session_id"]
        self._last_error = updated["last_error"]
        self._created_at = updated["created_at"]
        self._updated_at = updated["updated_at"]
