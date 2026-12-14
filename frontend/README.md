# AI 科研问答系统前端

面向计算机视觉与深度学习研究的科研问答系统前端，基于 Vue 3 + Vite 开发，包含两个核心应用：

- 📄 **论文精读助手**：逐段精读论文、梳理方法与实验细节（Chain 模式，流式输出）
- 🤖 **CV 科研问答智能体**：面向计算机视觉 / 深度学习的专业问答，支持工具调用（Agent 模式）

## 技术栈

- Vue 3 + Vite
- Vue Router
- Axios
- SSE (Server-Sent Events)

## 运行说明

### 安装依赖

```bash
npm install
```

### 启动开发服务器（端口 3001）

```bash
npm run dev
```

访问 `http://localhost:3001`

### 构建

```bash
npm run build
```

构建产物输出到 `dist/`。

## 后端

前端默认使用同源 `/api`。开发环境由 Vite 代理至 `http://127.0.0.1:8124`；生产环境由 `nginx.conf` 代理至 `host.docker.internal:8124`，可按部署环境修改代理目标。若后端不在该地址，可设置构建环境变量 `VITE_API_BASE_URL`，但跨域部署需后端允许相应来源；自定义地址不会经过默认代理。

登录后，工作台和“新建对话”提供科研问答、论文精读两种任务模式；知识库保留独立入口。科研问答可选择 Chain、ReAct、ToolCallingAgent 或 CodeAgent；论文 PDF 精读目前固定使用 Chain，依据现有 PDF 接口实现。引擎状态通过后端目录查询，状态未知或不可用时无法发起新对话。会话内切换引擎需确认并创建新会话，不携带已有上下文。

新会话会保存 `task_mode` 和 `engine`，列表与聊天页据此显示并恢复实际模式与引擎。例如科研问答 / Chain 与论文精读 / Chain 均使用 `doc`，但会打开不同入口。引擎切换会创建独立会话，不复制旧上下文。

未保存元数据的历史记录仍按 `chat_type` 保守标记“论文 / Chain”和“问答 / ReAct”；合并历史分别按论文精读和科研问答打开。旧记录的原入口不能可靠推断，直接访问历史旧链接时仍按该链接原有入口打开。对已有完整元数据的新会话，即使访问了其他旧入口，页面也会跳转到保存的正确入口。停止接收只关闭前端连接，不保证中断后端正在运行的任务。PDF 预览仅在当前页面有效，刷新后需重新选择文件。

更新时需重启后端，让 `init_tables()` 对 PostgreSQL `sessions` 表执行 `ADD COLUMN IF NOT EXISTS task_mode` 和 `engine`。迁移保留旧数据与原 `chat_type`；旧记录字段为 NULL，不会自动回填。数据库账号需要具备修改该表结构的权限；如果启动日志显示数据库初始化失败，应先解决数据库连接或权限问题再验证会话功能。前端与后端需一并更新。

登录页支持注册账号或访客一键体验。访客拥有独立的临时用户和 JWT/Redis 会话，默认 24 小时过期；默认最多创建 10 个会话、发起 30 次聊天，默认同一来源每小时最多创建 10 个访客。参数可在 `backend/.env` 配置 `GUEST_EXPIRE_HOURS`、`GUEST_MAX_SESSIONS`、`GUEST_MAX_REQUESTS`、`GUEST_CREATIONS_PER_HOUR`。生产反向代理场景下来源按服务端 `remote_addr` 计算，部署者需结合可信代理网络调整限流配置。

访客不能访问真实知识库或 CodeAgent。ReAct 和 ToolCalling 访客模式只开放时间工具，不装载 RAG、MCP、技能或子 Agent；正式账号的工具配置保持原样。退出体验会撤销登录态，访客数据在到期后由后端后台任务清理，默认每小时执行；如果后端停止，清理将在后端下次启动后继续，清理需要对 users、sessions、chat_messages、chat_summaries 表具有相应权限。访客切换正式账号时会退出访客，历史不会自动转移。

后端重启时还会对 `users` 增量添加 `is_guest` 和 `guest_expires_at` 字段。需要先启动 PostgreSQL 和 Redis，再启动新版后端及前端。普通聊天 SSE 现通过带 Bearer Token 的 fetch 发起；旧的无认证调用需要更新客户端。

知识库的文档导入使用既有后端语义：同名文件可能覆盖并重新索引已有文档。新建文档表单会检查当前已加载列表，避免常见同名覆盖；并发创建导致的重名仍需由服务端处理。

前端回归检查：

```bash
npm test
npm run build
```

主要接口：

- `POST /api/auth/register`、`POST /api/auth/login`、`GET /api/auth/userinfo`
- `GET /api/session/list?chat_type=doc|agent`
- `POST /api/session/create`、`PUT /api/session/rename`、`DELETE /api/session/<session_id>`
- `GET /api/session/<session_id>`（当前用户的会话元数据）、`GET /api/session/<session_id>/messages`、`GET /api/session/<session_id>/summary`
- 论文精读助手（Chain 模式）SSE：`GET /api/ai/paper_reader/chat/sse?message=...&session_id=...`
- PDF 精读 SSE：`POST /api/ai/paper_reader/pdf/sse`
- CV 科研问答智能体（Agent 模式）SSE：`GET /api/ai/cv_agent/chat?message=...&session_id=...`
- 引擎目录和流式对话：`GET /api/ai/engines`、`GET /api/ai/engine/chat`
- 知识库：`/api/rag/documents`、`/api/rag/status` 与单文档 `/refresh`

### SSE 事件协议

```
data: [THINKING]     心跳，忽略
data: [THINK] ...    思考过程
data: [STEP] ...     工具调用
data: [FINAL] ...    最终回答
data: [ERROR] ...    错误信息（红色气泡）
data: [DONE]         结束
```

Chain 模式直接推送原始文本分片（无前缀）。
