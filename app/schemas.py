from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

PermissionMode = Literal["default", "acceptEdits", "plan", "bypassPermissions"]
EffortLevel = Literal["low", "medium", "high", "max"]


class ThinkingConfigModel(BaseModel):
    type: Literal["adaptive", "enabled", "disabled"] = "adaptive"
    budget_tokens: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def validate_budget(self) -> "ThinkingConfigModel":
        if self.type == "enabled" and self.budget_tokens is None:
            raise ValueError("budget_tokens is required when thinking.type is 'enabled'")
        if self.type != "enabled" and self.budget_tokens is not None:
            raise ValueError("budget_tokens is only valid when thinking.type is 'enabled'")
        return self


class SessionConfigModel(BaseModel):
    model: str | None = None
    max_turns: int | None = Field(default=None, ge=1)
    max_budget_usd: float | None = Field(default=None, ge=0)
    permission_mode: PermissionMode = "default"
    cwd: str | None = None
    effort: EffortLevel | None = None
    thinking: ThinkingConfigModel | None = None
    include_partial_messages: bool = True
    fork_session: bool = False
    allowed_tools: list[str] = Field(default_factory=list)
    disallowed_tools: list[str] = Field(default_factory=list)
    system_prompt: str | None = None
    settings: str | None = None


class SessionConfigPatchModel(BaseModel):
    model: str | None = None
    max_turns: int | None = Field(default=None, ge=1)
    max_budget_usd: float | None = Field(default=None, ge=0)
    permission_mode: PermissionMode | None = None
    cwd: str | None = None
    effort: EffortLevel | None = None
    thinking: ThinkingConfigModel | None = None
    include_partial_messages: bool | None = None
    fork_session: bool | None = None
    allowed_tools: list[str] | None = None
    disallowed_tools: list[str] | None = None
    system_prompt: str | None = None
    settings: str | None = None


class CreateSessionRequest(BaseModel):
    config: SessionConfigModel | None = None
    resume: str | None = None
    fork_session: str | None = None

    @model_validator(mode="after")
    def validate_fork_resume(self) -> "CreateSessionRequest":
        if self.resume and self.fork_session:
            raise ValueError("resume and fork_session cannot both be set")
        return self


class ResumeSessionRequest(BaseModel):
    resume: str | None = None


class MessageRequest(BaseModel):
    content: str = Field(min_length=1)


class PermissionDecisionRequest(BaseModel):
    action: Literal["approve", "reject"]
    message: str | None = None
    updated_input: dict[str, Any] | None = None
    interrupt: bool = False


class SessionSnapshot(BaseModel):
    id: str
    status: str
    active: bool
    created_at: str
    updated_at: str
    config: dict[str, Any]
    latest_claude_session_id: str | None = None
    last_error: str | None = None
    subagents: list[dict[str, Any]] = Field(default_factory=list)


class MessageResponse(BaseModel):
    session: SessionSnapshot
    events: list[dict[str, Any]]


class PermissionRecord(BaseModel):
    id: str
    session_id: str
    tool_name: str
    input: dict[str, Any]
    suggestions: list[Any]
    status: str
    created_at: str
    updated_at: str
    decision: dict[str, Any] | None = None


class PermissionsResponse(BaseModel):
    session_id: str
    pending: list[PermissionRecord]


class SubagentRecord(BaseModel):
    agent_id: str
    agent_type: str | None = None
    status: Literal["running", "stopped"]
    started_at: str | None = None
    stopped_at: str | None = None
    agent_transcript_path: str | None = None
    stop_hook_active: bool | None = None
