# LangChain 学习 Demo (Python + Kimi)

基于 LangChain 的渐进式学习项目，使用 Python 开发，模型调用 Moonshot (Kimi) API，从命令行 CLI 开始，逐步掌握 LangChain 核心概念。

---

## 学习路径

| 阶段 | 主题 | 核心概念 | 状态 |
|------|------|----------|------|
| **阶段 1** | 基础 Chat CLI | `ChatModel`, `PromptTemplate`, `StrOutputParser`, `LCEL` | ✅ 已完成 |
| **阶段 2** | RAG (检索增强生成) | `Document Loader`, `Text Splitter`, `VectorStore`, `Retriever` | ✅ 已完成 |
| **阶段 3** | Agent (智能体) | `Tool`, `Function Calling`, `Agent Loop` | ✅ 已完成 |
| **阶段 4** | 记忆 / 多轮对话 | `ChatMessageHistory`, `RunnableWithMessageHistory`, `Session ID` | ✅ 已完成 |
| **阶段 5** | LangGraph 工作流 | `StateGraph`, `节点`, `边`, `条件路由` | ✅ 已完成 |
| **阶段 6** | 多智能体协作 | `Multi-Agent`, `Supervisor Pattern`, `Agent Handoff` | ✅ 已完成 |
| **阶段 7** | Claude Code Subagent | `Claude Code Skill`, `Subagent`, `Code Review` | ✅ 已完成 |
| **阶段 8** | Claude Code Agent Team | `Claude Code Skill`, `Agent Team`, `Parallel Subagents` | ✅ 已完成 |

### 各阶段说明

**阶段 1：基础 Chat CLI**
目标：跑通"用户输入 → Prompt 模板 → LLM 调用 → 字符串输出"的最小闭环。
核心文件：`src/demo_01_basic_chat.py`

**阶段 2：RAG（PostgreSQL + pgvector）**
目标：加载本地文档，切分并向量化存入 PostgreSQL 向量数据库，用户提问时先检索相关文档片段，再让 LLM 基于上下文回答。
核心文件：`src/demo_02_rag_pgvector.py`
运行方式：先确保 PostgreSQL 已启动且配置了 `DATABASE_URL`，第一次运行会自动构建向量索引并存入数据库，之后可直接从数据库加载进行问答。

**阶段 3：Agent**
目标：让 LLM 具备调用外部工具的能力（计算器、时间查询、知识检索），根据问题自主决定调用哪些工具。
核心文件：`src/demo_03_agent.py`
运行方式：`python src/demo_03_agent.py`，Agent 会自动判断需要调用哪个工具。

**阶段 4：记忆 / 多轮对话**
目标：实现有状态的对话，LLM 能记住之前的聊天内容，支持 PostgreSQL 持久化存储，可恢复历史会话。
核心文件：`src/demo_04_memory.py`
运行方式：`python src/demo_04_memory.py`，支持 `/new`、`/history`、`/clear` 命令管理会话。

**阶段 5：LangGraph 工作流**
目标：用 LangGraph 编排多步骤流程，演示智能客服路由系统：接收问题 → 智能分类 → 专业处理 → 返回结果。
核心文件：`src/demo_05_graph.py`
运行方式：`python src/demo_05_graph.py`，输入问题后系统自动路由到技术/账单/一般处理节点。

**阶段 6：多智能体协作**
目标：演示多个 AI Agent 协作完成复杂任务（内容创作），体验 Supervisor 协调模式。
核心文件：`src/demo_06_multi_agent.py`
团队构成：
- **协调员 (Supervisor)**：分配任务，协调流程
- **研究员 (Researcher)**：收集主题相关资料
- **撰稿人 (Writer)**：基于研究撰写内容
- **编辑 (Editor)**：审核润色，输出最终版本

运行方式：`python src/demo_06_multi_agent.py`，输入创作主题，观察多 Agent 协作过程。

**阶段 7：Claude Code Subagent 代码审查**
目标：演示 Claude Code 内置的 Subagent 能力，通过 Skill 启动专门的 `code-reviewer` subagent 对项目代码进行深度审查。
核心文件：`.claude/skills/subagent-code-reviewer.md` + `src/demo_07_subagent.py`
运行方式：在 Claude Code 对话中输入 `/subagent-code-reviewer` 或说"请用 subagent 审查 demo_06"。

**阶段 8：Claude Code Agent Team 周末出行规划**
目标：演示 Claude Code 的并行 Agent Team 能力，通过 Skill 同时启动 3 个专业 subagent（美食探员、景点向导、住宿管家），并行处理同一任务后汇总成完整攻略。
核心文件：`.claude/skills/travel-planning-team.md` + `src/demo_08_agent_team.py`
运行方式：在 Claude Code 对话中输入 `/travel-planning-team 杭州` 或说"帮我规划一下杭州的周末出行"。

---

## 环境准备

### 1. 创建虚拟环境并安装依赖

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

### 2. 配置 API Key

复制示例环境文件并填入你的 Moonshot API Key：

```bash
cp .env.example .env
```

编辑 `.env`：

```
MOONSHOT_API_KEY=your_api_key_here
```

> API Key 获取地址：https://platform.moonshot.cn/

---

## 快速开始

### 运行阶段 1：基础 Chat CLI

```bash
source venv/bin/activate
python src/demo_01_basic_chat.py
```

交互示例：

```
🤖 Kimi Chat CLI 已启动
输入 'exit' 或 'quit' 退出对话

你: 你好
Kimi: 你好！有什么我可以帮你的吗？

你: exit
再见!
```

### 运行阶段 2：RAG（检索增强生成）

```bash
source venv/bin/activate
python src/demo_02_rag.py
```

**第一次运行**会先加载 `data/` 目录下的 `.txt` 文档，切分文本并生成向量索引（保存在 `faiss_index/`）。
**后续运行**直接加载已有索引，无需重复构建。

交互示例：

```
正在从 /Users/.../agent-demo-langchain/data 加载文档...
共加载 1 个文档，开始切分...
切分为 4 个文本块，开始生成向量索引（可能需要一些时间）...
索引已保存到 /Users/.../agent-demo-langchain/faiss_index

🤖 Kimi RAG CLI 已启动
数据目录: /Users/.../agent-demo-langchain/data
输入 'exit' 或 'quit' 退出对话

你: LangChain 支持哪些核心组件
Kimi: 根据上下文，LangChain 的核心组件包括 Model I/O、Retrieval、Chains、Agents、Memory 和 LangGraph。

你: exit
再见!
```

### 运行阶段 6：多智能体协作

```bash
source venv/bin/activate
python src/demo_06_multi_agent.py
```

输入创作主题，观察 4 个 Agent 如何协作完成内容创作：

```
🤖 多智能体内容创作团队
团队成员: 协调员 → 研究员 → 撰稿人 → 编辑
输入创作主题，团队协作生成内容
输入 'exit' 或 'quit' 退出

创作主题: LangChain是什么

============================================================
📝 开始创作: LangChain是什么
============================================================

【协调员】: 分配任务给研究员...
【研究员】: 已完成资料收集
【协调员】: 分配任务给撰稿人...
【撰稿人】: 已完成草稿撰写
【协调员】: 分配任务给编辑...
【编辑】: 已完成审核

============================================================
📚 研究笔记
============================================================
...

============================================================
✅ 最终版本
============================================================
【最终版本】
...
```

---

## 项目结构

```
agent-demo-langchain/
├── README.md                     # 本文件
├── requirements.txt              # Python 依赖
├── pyproject.toml                # 项目配置
├── .env.example                  # 环境变量示例
├── data/                         # 放入本地文档（RAG 知识库来源）
│   └── langchain_intro.txt
├── faiss_index/                  # 自动生成的向量索引目录
├── src/
│   ├── __init__.py
│   ├── demo_01_basic_chat.py     # 阶段 1：基础 Chat CLI
│   ├── demo_02_rag_pgvector.py   # 阶段 2：RAG + PostgreSQL
│   ├── demo_03_agent.py          # 阶段 3：Agent
│   ├── demo_04_memory.py         # 阶段 4：记忆
│   ├── demo_05_graph.py          # 阶段 5：LangGraph
│   ├── demo_06_multi_agent.py    # 阶段 6：多智能体
│   ├── demo_07_subagent.py       # 阶段 7：Claude Code Subagent
│   └── demo_08_agent_team.py     # 阶段 8：Claude Code Agent Team
├── tests/
│   ├── __init__.py
│   ├── test_demo_01_basic_chat.py
│   ├── test_demo_02_rag.py
│   ├── test_demo_05_graph.py
│   ├── test_demo_06_multi_agent.py
│   ├── test_demo_07_subagent.py
│   └── test_demo_08_agent_team.py
└── .claude/
    └── skills/
        ├── subagent-code-reviewer.md  # Claude Code Skill (demo_07)
        └── travel-planning-team.md    # Claude Code Skill (demo_08)
```

---

## 运行测试

```bash
source venv/bin/activate
pytest tests/ -v
```

---

## 核心技术栈

- **Python** 3.10+
- **LangChain** + **LangChain-OpenAI**（通过 OpenAI 兼容接口调用 Kimi）
- **LangChain-Community** + **pgvector**（PostgreSQL 向量存储）
- **LangGraph**（工作流编排与多智能体）
- **PostgreSQL** + **psycopg**（数据持久化）
- **pytest**（测试）
