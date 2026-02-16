# Claude Code Bridge

基于 `claude-agent-sdk` 的 FastAPI 服务，提供多 session Claude 实例管理、权限审批流和会话持久化。

## 功能

- 最多 3 个并发 Claude session（可通过环境变量修改）
- 同一 session 内多轮对话（上下文保持）
- `can_use_tool` 权限请求捕获 + 外部审批 API
- 会话 resume（`resume` 参数恢复历史 Claude session）
- Fork session（`fork_session` 参数基于现有 bridge session 分叉新会话）
- Subagent 生命周期事件捕获（`SubagentStart` / `SubagentStop`）
- 模型参数动态修改（`model`、`thinking`、`max_turns` 等）
- SQLite 持久化（session 状态、消息事件、权限审批）
- OAuth 鉴权（复用 `~/.claude/.credentials.json` 的 `claudeAiOauth.accessToken`）

## 快速启动

```bash
pip install -e .
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

## 认证

HTTP 请求头：

```text
Authorization: Bearer <claudeAiOauth.accessToken>
```

WebSocket 支持两种方式：

- `Authorization` 头
- `?token=<claudeAiOauth.accessToken>` 查询参数

## 环境变量

- `BRIDGE_DB_PATH`：SQLite 文件路径（默认 `./data/bridge.db`）
- `BRIDGE_MAX_CONCURRENT_SESSIONS`：并发 session 上限（默认 `3`）
- `BRIDGE_PERMISSION_TIMEOUT_SECONDS`：权限审批超时秒数（默认 `900`）
- `BRIDGE_CLAUDE_CREDENTIALS_PATH`：Claude OAuth 凭据路径（默认 `~/.claude/.credentials.json`）

## API

- `POST /sessions` - 创建新 session
- `GET /sessions` - 列出所有 session
- `GET /sessions/{id}` - 获取 session 状态
- `DELETE /sessions/{id}` - 关闭 session
- `POST /sessions/{id}/message` - 发送消息
- `POST /sessions/{id}/resume` - 恢复历史 session
- `WS /sessions/{id}/stream` - 实时流事件
- `GET /sessions/{id}/permissions` - 获取待审批权限
- `GET /sessions/{id}/subagents` - 获取 subagent 状态
- `POST /sessions/{id}/permissions/{pid}` - 审批权限（approve/reject）
- `PATCH /sessions/{id}/config` - 修改模型参数
