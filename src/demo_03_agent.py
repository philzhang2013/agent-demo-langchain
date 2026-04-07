"""LangChain 学习 Demo - 阶段3: Agent (智能体)

让 LLM 具备调用外部工具的能力，根据用户问题自主决定调用哪些工具。
核心概念:
- Tool: 外部工具定义（函数描述 + 实现）
- Function Calling: LLM 以结构化格式请求工具调用
- Agent Loop: 处理工具调用和结果返回的循环
"""

import json
import os
import sys
from datetime import datetime

from dotenv import load_dotenv
from langchain_community.embeddings import ZhipuAIEmbeddings
from langchain_community.vectorstores import PGVector
from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

load_dotenv()

# 配置
DATABASE_URL = os.getenv("DATABASE_URL")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "langchain_docs")
LLM_MODEL = os.getenv("LLM_MODEL", "moonshot-v1-8k")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.moonshot.cn/v1")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.7"))
SEARCH_K = int(os.getenv("SEARCH_K", "3"))


def get_embeddings():
    """创建 Embedding 模型客户端。"""
    api_key = os.getenv("EMBEDDING_API_KEY")
    if not api_key:
        raise ValueError("错误: 请先在 .env 文件中设置 EMBEDDING_API_KEY")
    return ZhipuAIEmbeddings(
        model=os.getenv("EMBEDDING_MODEL", "embedding-3"),
        api_key=api_key,
        base_url=os.getenv("EMBEDDING_BASE_URL", "https://open.bigmodel.cn/api/paas/v4"),
    )


# ============ 工具定义 ============

def calculator(expression: str) -> str:
    """计算数学表达式。"""
    try:
        allowed = {"abs": abs, "max": max, "min": min, "pow": pow, "round": round}
        result = eval(expression, {"__builtins__": {}}, allowed)
        return str(result)
    except Exception as e:
        return f"计算错误: {e}"


def get_current_time() -> str:
    """获取当前时间。"""
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def search_knowledge(query: str) -> str:
    """从知识库搜索信息。"""
    try:
        embeddings = get_embeddings()
        vectorstore = PGVector(
            connection_string=DATABASE_URL,
            embedding_function=embeddings,
            collection_name=COLLECTION_NAME,
        )
        docs = vectorstore.similarity_search(query, k=SEARCH_K)
        if not docs:
            return "未找到相关知识。"
        results = []
        for i, doc in enumerate(docs, 1):
            content = doc.page_content[:200]
            results.append(f"[{i}] {content}...")
        return "\n".join(results)
    except Exception as e:
        return f"搜索错误: {e}"


# 工具注册表
TOOLS = {
    "calculator": {
        "func": calculator,
        "description": "计算数学表达式，如 '2+2', 'sqrt(16)'",
        "parameters": {
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"]
        }
    },
    "get_current_time": {
        "func": get_current_time,
        "description": "获取当前日期和时间",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    "search_knowledge": {
        "func": search_knowledge,
        "description": "从知识库搜索信息，如 'LangChain 是什么'",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"]
        }
    }
}


def get_tool_definitions():
    """生成工具定义供 LLM 使用。"""
    return [
        {"type": "function", "function": {"name": k, "description": v["description"], "parameters": v["parameters"]}}
        for k, v in TOOLS.items()
    ]


def run_agent_turn(llm, messages, max_iterations=5):
    """运行 Agent 的一轮对话（支持多步工具调用）。"""
    iteration = 0
    current_messages = list(messages)

    while iteration < max_iterations:
        iteration += 1

        # 调用 LLM
        response = llm.bind_tools(get_tool_definitions()).invoke(current_messages)

        # 检查是否需要工具调用
        if not response.tool_calls:
            # 直接返回结果
            current_messages.append(response)
            return response.content, current_messages

        # 添加 AI 的工具调用消息
        current_messages.append(response)

        # 执行工具调用
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_id = tool_call["id"]

            print(f"  🔧 调用工具: {tool_name}({json.dumps(tool_args, ensure_ascii=False)})")

            # 执行工具
            if tool_name in TOOLS:
                result = TOOLS[tool_name]["func"](**tool_args)
            else:
                result = f"未知工具: {tool_name}"

            print(f"  📤 工具返回: {result[:100]}{'...' if len(result) > 100 else ''}")

            # 添加工具结果消息
            current_messages.append(ToolMessage(content=result, tool_call_id=tool_id))

    return "达到最大迭代次数", current_messages


def run_cli():
    """运行 Agent CLI。"""
    api_key = os.getenv("MOONSHOT_API_KEY")
    if not api_key or api_key == "your_api_key_here":
        print("错误: 请先在 .env 文件中设置 MOONSHOT_API_KEY")
        sys.exit(1)

    if not DATABASE_URL:
        print("错误: 请先在 .env 文件中设置 DATABASE_URL")
        sys.exit(1)

    llm = ChatOpenAI(
        model=LLM_MODEL,
        api_key=api_key,
        base_url=LLM_BASE_URL,
        temperature=LLM_TEMPERATURE,
    )

    print("\n🤖 Kimi Agent CLI 已启动")
    print("可用工具: calculator, get_current_time, search_knowledge")
    print("输入 'exit' 或 'quit' 退出\n")

    messages = []

    while True:
        try:
            user_input = input("你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("再见!")
            break

        messages.append(HumanMessage(content=user_input))

        try:
            print("🤔 Agent 思考中...")
            result, messages = run_agent_turn(llm, messages)
            print(f"\nKimi: {result}\n")
            messages.append(AIMessage(content=result))
        except Exception as e:
            print(f"错误: {e}\n")


if __name__ == "__main__":
    run_cli()
