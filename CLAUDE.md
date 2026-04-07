# CLAUDE.md

本文件为 Claude Code (claude.ai/code) 提供本项目代码库的指引。

## 项目概述

LangChain 学习演示项目，使用 Python 开发，调用 Moonshot (Kimi) API，通过命令行 CLI 演示逐步掌握 LangChain 核心概念。

## 常用命令

所有 Python 命令必须使用虚拟环境：

```bash
# 运行演示
venv/bin/python src/demo_01_basic_chat.py
venv/bin/python src/demo_02_rag_pgvector.py

# 运行测试
venv/bin/pytest tests/ -v
venv/bin/pytest tests/test_demo_01_basic_chat.py -v

# 安装依赖
venv/bin/pip install -r requirements.txt
```

## 项目架构

### 演示结构

项目采用渐进式学习路径，共 5 个阶段：

| 阶段 | 文件 | 说明 |
|------|------|------|
| 1 | `src/demo_01_basic_chat.py` | 基础对话 CLI，LCEL 管道 |
| 2 | `src/demo_02_rag_pgvector.py` | RAG + PostgreSQL + pgvector |
| 3 | `src/demo_03_agent.py` | Agent + Function Calling + 工具调用 |
| 4 | `src/demo_04_memory.py` | 多轮对话 + PostgreSQL 记忆存储 |
| 5 | `src/demo_05_graph.py` | LangGraph 工作流 + 智能路由 |
| 6 | `src/demo_06_multi_agent.py` | 多智能体协作 + Supervisor 模式 |
| 7 | `.claude/skills/subagent-code-reviewer.md`<br>`src/demo_07_subagent.py` | Claude Code Subagent + Skill 代码审查 |
| 8 | `.claude/skills/travel-planning-team.md`<br>`src/demo_08_agent_team.py` | Claude Code Agent Team + 并行 Subagent 规划 |

### 环境配置

`.env` 文件中的环境变量：

**API 密钥（必需）**
- `MOONSHOT_API_KEY` - Kimi 大模型 API 密钥
- `EMBEDDING_API_KEY` - 智谱 AI embedding API 密钥

**Embedding 配置**
- `EMBEDDING_BASE_URL` - 默认：`https://open.bigmodel.cn/api/paas/v4`
- `EMBEDDING_MODEL` - 默认：`embedding-3`（可选：`embedding-2`）

**数据库配置（必需）**
- `DATABASE_URL` - PostgreSQL 连接字符串，示例：`postgresql://postgres:123456@127.0.0.1:5432/postgres`

**RAG 配置（可选，有默认值）**
- `DATA_DIR` - 文档数据目录，默认：`项目根目录/data`
- `COLLECTION_NAME` - 向量集合名称，默认：`langchain_docs`
- `CHUNK_SIZE` - 文本切分块大小，默认：`500`
- `CHUNK_OVERLAP` - 文本切分重叠大小，默认：`50`
- `SEARCH_K` - 检索返回文档数，默认：`3`

**LLM 配置（可选，有默认值）**
- `LLM_MODEL` - 模型名称，默认：`moonshot-v1-8k`
- `LLM_BASE_URL` - 模型 API 地址，默认：`https://api.moonshot.cn/v1`
- `LLM_TEMPERATURE` - 温度参数，默认：`0.7`

**高级配置（可选）**
- `RAG_TEMPLATE` - 自定义 RAG Prompt 模板，需包含 `{context}` 和 `{question}` 占位符

**记忆配置（可选）**
- `HISTORY_TABLE_NAME` - 对话历史表名，默认：`chat_history`
- `SESSION_ID` - 指定会话 ID 恢复历史对话，为空则自动生成

### 向量数据库

使用 **PostgreSQL + pgvector** 存储向量：

- 集合表：`langchain_pg_collection` - 存储集合元数据
- 向量表：`langchain_pg_embedding` - 存储文档内容和向量（2048 维，智谱 embedding-3）

### RAG 数据流

```
data/*.txt → TextLoader → RecursiveCharacterTextSplitter → ZhipuAIEmbeddings → PGVector → Retriever → ChatOpenAI
```

- 源文档：将 `.txt` 文件放入 `data/` 目录
- 文本切分：500 字符，重叠 50 字符
- 检索：返回最相似的 3 个文本块

### 使用 psql 查询向量数据库

```sql
-- 查看所有集合
SELECT name FROM langchain_pg_collection;

-- 查看文档数量
SELECT COUNT(*) FROM langchain_pg_embedding;

-- 查看集合 UUID（用于精确查询）
SELECT uuid, name FROM langchain_pg_collection WHERE name = 'langchain_docs';

-- 查询某个集合中的所有文档
SELECT
    uuid,
    LEFT(document, 100) as 内容预览,
    cmetadata->>'source' as 来源文件
FROM langchain_pg_embedding
WHERE collection_id = '集合的UUID'
LIMIT 5;

-- 向量相似度搜索（需先将查询文本向量化）
-- 示例：使用已知的向量值查询
SELECT
    uuid,
    LEFT(document, 100) as 内容,
    embedding <-> '[0.1,-0.2,0.3,...]' as 距离
FROM langchain_pg_embedding
WHERE collection_id = '集合的UUID'
ORDER BY embedding <-> '[0.1,-0.2,0.3,...]'
LIMIT 3;
```

### 测试模式

测试使用 unittest.mock 来模拟 API 调用：

```python
@patch("src.demo_01_basic_chat.ChatOpenAI")
def test_something(mock_chat_class):
    mock_model = MagicMock()
    mock_chat_class.return_value = mock_model
    # ... 测试逻辑
```

## 依赖说明

`requirements.txt` 关键包：
- `langchain>=0.3.0` - 核心框架
- `langchain-openai>=0.3.0` - OpenAI 兼容 API（用于 Kimi）
- `pgvector>=0.2.0` - PostgreSQL 向量扩展
- `psycopg2-binary>=2.9.0` - PostgreSQL 驱动
- `zhipuai>=2.0.0` - 智谱 AI SDK（embedding）

注意：需要 `numpy<2`，因为 faiss-cpu 兼容性要求。
