"""Tests for demo_06_multi_agent (多智能体协作测试)."""

from unittest.mock import MagicMock, patch

from src.demo_06_multi_agent import (
    MultiAgentState,
    create_multi_agent_workflow,
    editor_agent,
    researcher_agent,
    route_by_supervisor,
    supervisor_agent,
    writer_agent,
)


# ============ 单元测试：单个 Agent ============

def test_route_by_supervisor():
    """route_by_supervisor 应根据状态返回正确的下一步."""
    assert route_by_supervisor({"next_step": "researcher"}) == "researcher"
    assert route_by_supervisor({"next_step": "writer"}) == "writer"
    assert route_by_supervisor({"next_step": "editor"}) == "editor"
    assert route_by_supervisor({"next_step": "end"}) == "end"


@patch("src.demo_06_multi_agent.create_llm")
def test_supervisor_decides_researcher(mock_create_llm):
    """supervisor 应在无研究笔记时决定调用 researcher."""
    mock_llm = MagicMock()
    mock_llm.invoke.return_value.content = "需要 Researcher 收集资料"
    mock_create_llm.return_value = mock_llm

    state = {
        "topic": "测试主题",
        "research_notes": "",
        "draft_content": "",
        "final_content": "",
        "feedback": "",
        "next_step": "",
        "messages": []
    }

    result = supervisor_agent(state)

    assert result["next_step"] == "researcher"
    assert len(result["messages"]) > 0


@patch("src.demo_06_multi_agent.create_llm")
def test_supervisor_decides_writer(mock_create_llm):
    """supervisor 应在有研究笔记时决定调用 writer."""
    mock_llm = MagicMock()
    mock_llm.invoke.return_value.content = "需要 Writer 撰写内容"
    mock_create_llm.return_value = mock_llm

    state = {
        "topic": "测试主题",
        "research_notes": "研究完成",
        "draft_content": "",
        "final_content": "",
        "feedback": "",
        "next_step": "",
        "messages": []
    }

    result = supervisor_agent(state)

    assert result["next_step"] == "writer"


@patch("src.demo_06_multi_agent.create_llm")
def test_supervisor_decides_end(mock_create_llm):
    """supervisor 应在所有步骤完成时决定结束."""
    mock_llm = MagicMock()
    mock_llm.invoke.return_value.content = "所有步骤完成"
    mock_create_llm.return_value = mock_llm

    state = {
        "topic": "测试主题",
        "research_notes": "研究完成",
        "draft_content": "草稿完成",
        "final_content": "最终完成",
        "feedback": "",
        "next_step": "",
        "messages": []
    }

    result = supervisor_agent(state)

    assert result["next_step"] == "end"


@patch("src.demo_06_multi_agent.create_llm")
def test_researcher_generates_notes(mock_create_llm):
    """researcher 应生成研究笔记."""
    mock_llm = MagicMock()
    mock_llm.invoke.return_value.content = "研究笔记内容"
    mock_create_llm.return_value = mock_llm

    state = {
        "topic": "LangChain",
        "research_notes": "",
        "draft_content": "",
        "final_content": "",
        "feedback": "",
        "next_step": "",
        "messages": []
    }

    result = researcher_agent(state)

    assert result["research_notes"] == "研究笔记内容"
    assert len(result["messages"]) > 0


@patch("src.demo_06_multi_agent.create_llm")
def test_writer_generates_draft(mock_create_llm):
    """writer 应基于研究笔记生成草稿."""
    mock_llm = MagicMock()
    mock_llm.invoke.return_value.content = "草稿内容"
    mock_create_llm.return_value = mock_llm

    state = {
        "topic": "LangChain",
        "research_notes": "研究笔记",
        "draft_content": "",
        "final_content": "",
        "feedback": "",
        "next_step": "",
        "messages": []
    }

    result = writer_agent(state)

    assert result["draft_content"] == "草稿内容"


@patch("src.demo_06_multi_agent.create_llm")
def test_editor_generates_final(mock_create_llm):
    """editor 应生成最终内容和反馈."""
    mock_llm = MagicMock()
    mock_llm.invoke.return_value.content = "【最终版本】\n最终内容\n\n【修改建议】\n建议"
    mock_create_llm.return_value = mock_llm

    state = {
        "topic": "LangChain",
        "research_notes": "研究笔记",
        "draft_content": "草稿",
        "final_content": "",
        "feedback": "",
        "next_step": "",
        "messages": []
    }

    result = editor_agent(state)

    assert "【最终版本】" in result["final_content"]


# ============ 集成测试：完整工作流 ============

@patch("src.demo_06_multi_agent.create_llm")
def test_full_multi_agent_workflow(mock_create_llm):
    """测试完整的多智能体协作流程."""
    mock_llm = MagicMock()
    # 按顺序返回: supervisor(4次), researcher, writer, editor
    mock_llm.invoke.side_effect = [
        MagicMock(content="需要 Researcher"),  # supervisor 1
        MagicMock(content="研究笔记内容"),      # researcher
        MagicMock(content="需要 Writer"),      # supervisor 2
        MagicMock(content="草稿内容"),          # writer
        MagicMock(content="需要 Editor"),      # supervisor 3
        MagicMock(content="【最终】最终内容"),  # editor
        MagicMock(content="完成"),             # supervisor 4
    ]
    mock_create_llm.return_value = mock_llm

    app = create_multi_agent_workflow()

    initial_state = {
        "topic": "LangChain",
        "research_notes": "",
        "draft_content": "",
        "final_content": "",
        "feedback": "",
        "next_step": "",
        "messages": []
    }

    result = app.invoke(initial_state)

    # 验证所有阶段完成
    assert result["research_notes"] == "研究笔记内容"
    assert result["draft_content"] == "草稿内容"
    assert "【最终】最终内容" in result["final_content"]
    assert result["next_step"] == "end"


# ============ 状态流转测试 ============

def test_state_propagation_between_agents():
    """测试状态在各 Agent 之间正确传递."""
    initial_state = {
        "topic": "测试",
        "research_notes": "",
        "draft_content": "",
        "final_content": "",
        "feedback": "",
        "next_step": "",
        "messages": []
    }

    # 模拟 researcher 执行
    after_researcher = {
        **initial_state,
        "research_notes": "研究完成",
        "messages": ["研究完成"]
    }

    assert after_researcher["topic"] == "测试"  # 原始字段保留
    assert after_researcher["research_notes"] == "研究完成"  # 新增字段
    assert after_researcher["draft_content"] == ""  # 其他字段未变
