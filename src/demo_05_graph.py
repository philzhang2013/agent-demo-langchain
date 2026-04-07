"""LangChain 学习 Demo - 阶段5: LangGraph 工作流

使用 LangGraph 编排多步骤流程。
核心概念:
- StateGraph: 定义工作流结构和状态转换
- State: 跨节点共享的状态数据
- Nodes: 处理节点（函数）
- Edges: 边（条件路由）
- Checkpointer: 持久化状态到 PostgreSQL

示例场景: 智能客服路由系统
- 接收用户问题
- 路由到不同处理节点（技术/账单/一般）
- 各节点处理并返回结果
"""

import os
import sys
from typing import Literal, TypedDict

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END

load_dotenv()

# 配置
DATABASE_URL = os.getenv("DATABASE_URL")
LLM_MODEL = os.getenv("LLM_MODEL", "moonshot-v1-8k")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.moonshot.cn/v1")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.7"))


# ============ 状态定义 ============

class SupportState(TypedDict):
    """客服工作流状态。"""
    query: str           # 用户问题
    category: str        # 分类结果
    response: str        # 最终回答
    routing_reason: str  # 路由原因


# ============ 节点函数 ============

def route_query(state: SupportState) -> SupportState:
    """路由节点：分析问题类型。"""
    llm = ChatOpenAI(
        model=LLM_MODEL,
        api_key=os.getenv("MOONSHOT_API_KEY"),
        base_url=LLM_BASE_URL,
        temperature=0.3,  # 低温度确保分类稳定
    )

    prompt = """分析以下用户问题，判断属于哪类：
- "technical": 技术问题（如：系统报错、功能使用、API调用）
- "billing": 账单问题（如：费用、付款、发票、退款）
- "general": 一般咨询（如：产品介绍、联系方式、其他）

只返回类别名称，不要解释。

问题: {query}
类别:"""

    response = llm.invoke(prompt.format(query=state["query"]))
    category = response.content.strip().lower()

    # 标准化类别
    if "technical" in category or "技术" in category:
        category = "technical"
    elif "billing" in category or "账单" in category or "费用" in category or "付款" in category:
        category = "billing"
    else:
        category = "general"

    return {
        **state,
        "category": category,
        "routing_reason": f"检测到关键词，分类为: {category}"
    }


def handle_technical(state: SupportState) -> SupportState:
    """技术问题处理节点。"""
    llm = ChatOpenAI(
        model=LLM_MODEL,
        api_key=os.getenv("MOONSHOT_API_KEY"),
        base_url=LLM_BASE_URL,
        temperature=LLM_TEMPERATURE,
    )

    messages = [
        SystemMessage(content="你是技术支持专家，擅长解40-决系统和API相关问题。提供清晰的步骤和示例。"),
        HumanMessage(content=state["query"])
    ]

    response = llm.invoke(messages)
    return {**state, "response": f"【技术支持】\n{response.content}"}


def handle_billing(state: SupportState) -> SupportState:
    """账单问题处理节点。"""
    llm = ChatOpenAI(
        model=LLM_MODEL,
        api_key=os.getenv("MOONSHOT_API_KEY"),
        base_url=LLM_BASE_URL,
        temperature=LLM_TEMPERATURE,
    )

    messages = [
        SystemMessage(content="你是账单专员，处理费用、付款、发票相关问题。提供准确的费用说明和操作流程。"),
        HumanMessage(content=state["query"])
    ]

    response = llm.invoke(messages)
    return {**state, "response": f"【账单服务】\n{response.content}"}


def handle_general(state: SupportState) -> SupportState:
    """一般咨询处理节点。"""
    llm = ChatOpenAI(
        model=LLM_MODEL,
        api_key=os.getenv("MOONSHOT_API_KEY"),
        base_url=LLM_BASE_URL,
        temperature=LLM_TEMPERATURE,
    )

    messages = [
        SystemMessage(content="你是客服代表，友好地回答一般性问题。"),
        HumanMessage(content=state["query"])
    ]

    response = llm.invoke(messages)
    return {**state, "response": f"【客户服务】\n{response.content}"}


# ============ 条件路由 ============

def get_next_node(state: SupportState) -> Literal["technical", "billing", "general"]:
    """根据分类结果决定下一个节点。"""
    return state["category"]


# ============ 构建工作流 ============

def create_workflow():
    """创建客服路由工作流。"""
    # 创建状态图
    workflow = StateGraph(SupportState)

    # 添加节点
    workflow.add_node("router", route_query)
    workflow.add_node("technical", handle_technical)
    workflow.add_node("billing", handle_billing)
    workflow.add_node("general", handle_general)

    # 设置入口点
    workflow.set_entry_point("router")

    # 添加条件边：从 router 根据 category 路由到不同处理节点
    workflow.add_conditional_edges(
        "router",
        get_next_node,
        {
            "technical": "technical",
            "billing": "billing",
            "general": "general"
        }
    )

    # 所有处理节点都连接到结束
    workflow.add_edge("technical", END)
    workflow.add_edge("billing", END)
    workflow.add_edge("general", END)

    return workflow.compile()




# ============ CLI ============

def run_cli():
    """运行 LangGraph CLI。"""
    api_key = os.getenv("MOONSHOT_API_KEY")
    if not api_key or api_key == "your_api_key_here":
        print("错误: 请先在 .env 文件中设置 MOONSHOT_API_KEY")
        sys.exit(1)

    if not DATABASE_URL:
        print("错误: 请先在 .env 文件中设置 DATABASE_URL")
        sys.exit(1)

    print("\n🔗 LangGraph 智能客服系统")
    print("工作流: 问题接收 → 智能分类 → 专业处理 → 返回结果")
    print("输入 'exit' 或 'quit' 退出\n")

    # 创建工作流
    app = create_workflow()
    print("✅ 工作流初始化成功\n")

    while True:
        try:
            user_input = input("用户问题: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("再见!")
            break

        # 准备输入状态
        initial_state = {"query": user_input, "category": "", "response": "", "routing_reason": ""}

        try:
            print("\n📊 执行工作流...")

            # 执行工作流
            result = app.invoke(initial_state)

            # 显示执行过程
            print(f"  🏷️  分类: {result['category']}")
            print(f"  📋 路由说明: {result['routing_reason']}")
            print(f"\n{result['response']}\n")

        except Exception as e:
            print(f"❌ 执行错误: {e}\n")


if __name__ == "__main__":
    run_cli()
