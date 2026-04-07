"""LangChain 学习 Demo - 阶段6: 多智能体协作 (Multi-Agent)

演示多个 AI Agent 协作完成复杂任务。
核心概念:
- Supervisor Pattern: 协调员分配任务给专业 Agent
- Agent State: 共享状态，各 Agent 读写不同字段
- Send API: LangGraph 并行调用多个 Agent
- Handoff: Agent 之间的任务交接

场景: 内容创作团队
- Supervisor: 任务协调
- Researcher: 资料收集
- Writer: 内容撰写
- Editor: 审核编辑
"""

import os
import sys
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

load_dotenv()

# 配置
LLM_MODEL = os.getenv("LLM_MODEL", "moonshot-v1-8k")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.moonshot.cn/v1")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.7"))


# ============ 共享状态定义 ============

class MultiAgentState(TypedDict):
    """多智能体共享状态。"""
    # 输入
    topic: str                    # 创作主题

    # Researcher 输出
    research_notes: str           # 研究笔记

    # Writer 输出
    draft_content: str            # 草稿内容

    # Editor 输出
    final_content: str            # 最终内容
    feedback: str                 # 编辑反馈

    # 控制
    next_step: str                # 下一步执行哪个 Agent
    messages: Annotated[list, add_messages]  # 对话历史


# ============ Agent 定义 ============

def create_llm():
    """创建 LLM 实例。"""
    return ChatOpenAI(
        model=LLM_MODEL,
        api_key=os.getenv("MOONSHOT_API_KEY"),
        base_url=LLM_BASE_URL,
        temperature=LLM_TEMPERATURE,
    )


def supervisor_agent(state: MultiAgentState) -> MultiAgentState:
    """协调员 Agent：分析任务状态，决定下一步。"""
    llm = create_llm()

    # 根据当前状态决定下一步
    if not state.get("research_notes"):
        decision = "需要 Researcher 收集资料"
        next_step = "researcher"
    elif not state.get("draft_content"):
        decision = "需要 Writer 撰写内容"
        next_step = "writer"
    elif not state.get("final_content"):
        decision = "需要 Editor 审核编辑"
        next_step = "editor"
    else:
        decision = "所有步骤完成"
        next_step = "end"

    prompt = f"""你是内容创作团队的协调员。

当前任务状态:
- 主题: {state['topic']}
- 研究笔记: {'已完成' if state.get('research_notes') else '未完成'}
- 草稿: {'已完成' if state.get('draft_content') else '未完成'}
- 最终稿: {'已完成' if state.get('final_content') else '未完成'}

你的决定: {decision}

请简要说明你如何协调团队工作。"""

    response = llm.invoke([HumanMessage(content=prompt)])

    return {
        **state,
        "next_step": next_step,
        "messages": [HumanMessage(content=f"【协调员】: {response.content}")]
    }


def researcher_agent(state: MultiAgentState) -> MultiAgentState:
    """研究员 Agent：收集主题相关资料。"""
    llm = create_llm()

    prompt = f"""你是专业的研究员。请针对以下主题收集关键信息：

主题: {state['topic']}

请提供:
1. 核心概念解释
2. 关键要点（3-5条）
3. 相关背景知识

以结构化的方式输出研究笔记。"""

    response = llm.invoke([HumanMessage(content=prompt)])

    return {
        **state,
        "research_notes": response.content,
        "messages": [HumanMessage(content=f"【研究员】: 已完成资料收集")]
    }


def writer_agent(state: MultiAgentState) -> MultiAgentState:
    """撰稿人 Agent：基于研究笔记撰写内容。"""
    llm = create_llm()

    prompt = f"""你是专业的撰稿人。请基于以下研究笔记撰写一篇完整的文章：

主题: {state['topic']}

研究笔记:
{state.get('research_notes', '无')}

要求:
1. 结构清晰，有引言、正文、结论
2. 语言流畅，通俗易懂
3. 适当使用小标题

请输出完整的文章内容。"""

    response = llm.invoke([HumanMessage(content=prompt)])

    return {
        **state,
        "draft_content": response.content,
        "messages": [HumanMessage(content=f"【撰稿人】: 已完成草稿撰写")]
    }


def editor_agent(state: MultiAgentState) -> MultiAgentState:
    """编辑 Agent：审核和润色内容。"""
    llm = create_llm()

    prompt = f"""你是资深的编辑。请审核并润色以下文章：

主题: {state['topic']}

草稿内容:
{state.get('draft_content', '无')}

要求:
1. 检查逻辑是否清晰
2. 修正语法和错别字
3. 优化表达方式
4. 输出最终版本和修改建议

请按以下格式输出:
【最终版本】
...

【修改建议】
..."""

    response = llm.invoke([HumanMessage(content=prompt)])

    return {
        **state,
        "final_content": response.content,
        "messages": [HumanMessage(content=f"【编辑】: 已完成审核")]
    }


# ============ 路由逻辑 ============

def route_by_supervisor(state: MultiAgentState) -> str:
    """根据协调员的决定路由到下一步。"""
    return state["next_step"]


# ============ 构建多智能体工作流 ============

def create_multi_agent_workflow():
    """创建多智能体协作工作流。"""
    workflow = StateGraph(MultiAgentState)

    # 添加所有 Agent 节点
    workflow.add_node("supervisor", supervisor_agent)
    workflow.add_node("researcher", researcher_agent)
    workflow.add_node("writer", writer_agent)
    workflow.add_node("editor", editor_agent)

    # 设置入口点
    workflow.set_entry_point("supervisor")

    # 协调员路由到各个 Agent
    workflow.add_conditional_edges(
        "supervisor",
        route_by_supervisor,
        {
            "researcher": "researcher",
            "writer": "writer",
            "editor": "editor",
            "end": END
        }
    )

    # 各 Agent 执行完成后返回协调员
    workflow.add_edge("researcher", "supervisor")
    workflow.add_edge("writer", "supervisor")
    workflow.add_edge("editor", "supervisor")

    return workflow.compile()


# ============ CLI ============

def run_cli():
    """运行多智能体 CLI。"""
    api_key = os.getenv("MOONSHOT_API_KEY")
    if not api_key or api_key == "your_api_key_here":
        print("错误: 请先在 .env 文件中设置 MOONSHOT_API_KEY")
        sys.exit(1)

    print("\n🤖 多智能体内容创作团队")
    print("团队成员: 协调员 → 研究员 → 撰稿人 → 编辑")
    print("输入创作主题，团队协作生成内容")
    print("输入 'exit' 或 'quit' 退出\n")

    app = create_multi_agent_workflow()

    while True:
        try:
            topic = input("创作主题: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见!")
            break

        if not topic:
            continue
        if topic.lower() in {"exit", "quit"}:
            print("再见!")
            break

        # 初始化状态
        initial_state = {
            "topic": topic,
            "research_notes": "",
            "draft_content": "",
            "final_content": "",
            "feedback": "",
            "next_step": "",
            "messages": []
        }

        try:
            print("\n" + "="*60)
            print(f"📝 开始创作: {topic}")
            print("="*60 + "\n")

            # 执行工作流
            result = app.invoke(initial_state)

            # 显示各阶段输出
            print("\n" + "="*60)
            print("📚 研究笔记")
            print("="*60)
            print(result["research_notes"][:500] + "..." if len(result["research_notes"]) > 500 else result["research_notes"])

            print("\n" + "="*60)
            print("✍️  草稿内容")
            print("="*60)
            print(result["draft_content"][:500] + "..." if len(result["draft_content"]) > 500 else result["draft_content"])

            print("\n" + "="*60)
            print("✅ 最终版本")
            print("="*60)
            print(result["final_content"])
            print("\n")

        except Exception as e:
            print(f"\n❌ 执行错误: {e}\n")


if __name__ == "__main__":
    run_cli()
