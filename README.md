# Agentic_RAG

`Agentic_RAG` 是一个基于 `FastAPI + LangChain + Milvus + PostgreSQL + Redis + Vue 3` 的本地知识库问答项目，支持文档上传、分层分块、向量检索、Auto-merging、流式对话和 LangSmith 评测。

## 核心能力

- 三级分块：`L1/L2/L3` 分层切分文档。
- Leaf-only 向量化：仅对叶子块做 embedding，父块写入 PostgreSQL 以降低向量冗余。
- Auto-merging：命中多个相邻叶子块时自动回溯父块，保留上下文完整性。
- 混合检索：支持 dense + sparse 检索与 rerank 扩展。
- LangSmith 评测：可对真实问答链路做数据集评测。

## 目录结构

- `backend/`：FastAPI 后端、RAG 流程、向量写入、鉴权与缓存。
- `frontend/`：前端页面。
- `scripts/`：实验脚本，包括向量冗余与检索效果对比。
- `test_langsmith_eval.py`：LangSmith 评测入口。

## 环境准备

- Python `3.12+`
- Conda 或 venv
- Docker Desktop

推荐使用已有环境：

```powershell
conda activate angtic_rag
```

## 安装依赖

```powershell
pip install -e .
```

如果你使用 `uv`，也可以：

```powershell
uv sync
```

## 配置环境变量

复制 `.env.example` 为 `.env`，再填入你自己的模型与服务配置。

```powershell
Copy-Item .env.example .env
```

注意：

- 不要把真实 API Key 提交到仓库。
- `.env` 已被 `.gitignore` 忽略。

## 启动依赖服务

```powershell
docker compose up -d postgres redis etcd minio standalone
```

当前默认端口：

- PostgreSQL：`55432`
- Redis：`56379`
- Milvus：`59530`
- Milvus health：`59091`
- MinIO API：`59000`
- MinIO Console：`59001`

## 启动后端

```powershell
python backend/app.py
```

或：

```powershell
uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload
```

访问地址：

- 首页：`http://127.0.0.1:8000/`
- Swagger：`http://127.0.0.1:8000/docs`

## 文档上传

1. 注册管理员账号。
2. 注册时填写 `role=admin`。
3. `admin_code` 使用你在 `.env` 中配置的 `ADMIN_INVITE_CODE`。
4. 登录后在前端页面或 Swagger 的 `/documents/upload` 上传 `pdf/doc/docx/xls/xlsx`。

## LangSmith 评测

项目内置评测脚本：`test_langsmith_eval.py`

运行方式：

```powershell
conda activate angtic_rag
docker compose up -d postgres redis etcd minio standalone

$env:LANGSMITH_API_KEY="your_langsmith_key"
$env:LANGSMITH_TRACING="true"
$env:LANGSMITH_ENDPOINT="https://api.smith.langchain.com"
$env:LANGSMITH_PROJECT="Agentic_RAG-Eval"

python test_langsmith_eval.py
```

说明：

- 评测脚本会直接调用后端核心链路，不要求你先启动网页服务。
- 但 PostgreSQL、Redis、Milvus 这些依赖需要先启动。

## 实验脚本

- `scripts/measure_vector_redundancy.py`：量化 Leaf-only 向量化带来的向量冗余降低。
- `scripts/compare_retrieval_quality.py`：对比“全量向量化”与“Leaf-only + Auto-merging”的检索支持度。

## 安全建议

- 使用 `.env.example` 作为模板。
- 推送前先执行 `git status`，确认没有把 `.env`、日志文件或临时测试文档加入版本控制。
- 如果 API Key 曾经在聊天记录或其他地方明文出现过，建议到对应平台进行轮换。
