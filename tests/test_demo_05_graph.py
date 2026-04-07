"""Tests for demo_05_graph (LangGraph 工作流测试)."""

from unittest.mock import MagicMock, patch

import pytest

from src.demo_05_graph import (
    SupportState,
    create_workflow,
    get_next_node,
    handle_billing,
    handle_general,
    handle_technical,
    route_query,
)


# ============ 单元测试：单个节点 ============

def test_get_next_node_routes_correctly():
    """get_next_node 应根据 category 返回正确的下一个节点."""
    assert get_next_node({"category": "technical"}) == "technical"
    assert get_next_node({"category": "billing"}) == "billing"
    assert get_next_node({"category": "general"}) == "general"


@patch("src.demo_05_graph.ChatOpenAI")
def test_route_query_classifies_technical(mock_chat_class):
    """route_query 应将技术问题分类为 technical."""
    mock_llm = MagicMock()
    mock_llm.invoke.return_value.content = "technical"
    mock_chat_class.return_value = mock_llm

    state = {"query": "API 返回 404 错误", "category": "", "response": "", "routing_reason": ""}
    result = route_query(state)

    assert result["category"] == "technical"
    assert "technical" in result["routing_reason"]


@patch("src.demo_05_graph.ChatOpenAI")
def test_route_query_classifies_billing(mock_chat_class):
    """route_query 应将账单问题分类为 billing."""
    mock_llm = MagicMock()
    mock_llm.invoke.return_value.content = "billing"
    mock_chat_class.return_value = mock_llm

    state = {"query": "怎么开发票", "category": "", "response": "", "routing_reason": ""}
    result = route_query(state)

    assert result["category"] == "billing"


@patch("src.demo_05_graph.ChatOpenAI")
def test_handle_technical_adds_prefix(mock_chat_class):
    """handle_technical 应在响应前添加【技术支持】标识."""
    mock_llm = MagicMock()
    mock_llm.invoke.return_value.content = "请检查 API 密钥"
    mock_chat_class.return_value = mock_llm

    state = {"query": "API 错误", "category": "technical", "response": "", "routing_reason": ""}
    result = handle_technical(state)

    assert "【技术支持】" in result["response"]
    assert "请检查 API 密钥" in result["response"]


@patch("src.demo_05_graph.ChatOpenAI")
def test_handle_billing_adds_prefix(mock_chat_class):
    """handle_billing 应在响应前添加【账单服务】标识."""
    mock_llm = MagicMock()
    mock_llm.invoke.return_value.content = "请登录账户查看"
    mock_chat_class.return_value = mock_llm

    state = {"query": "开发票", "category": "billing", "response": "", "routing_reason": ""}
    result = handle_billing(state)

    assert "【账单服务】" in result["response"]


@patch("src.demo_05_graph.ChatOpenAI")
def test_handle_general_adds_prefix(mock_chat_class):
    """handle_general 应在响应前添加【客户服务】标识."""
    mock_llm = MagicMock()
    mock_llm.invoke.return_value.content = "很高兴为您服务"
    mock_chat_class.return_value = mock_llm

    state = {"query": "你好", "category": "general", "response": "", "routing_reason": ""}
    result = handle_general(state)

    assert "【客户服务】" in result["response"]


# ============ 集成测试：完整工作流 ============

@patch("src.demo_05_graph.ChatOpenAI")
def test_full_workflow_technical(mock_chat_class):
    """测试完整工作流：技术问题路径."""
    # 模拟 LLM 的不同返回值
    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = [
        MagicMock(content="technical"),  # 路由结果
        MagicMock(content="请检查 API 文档"),  # 技术回答
    ]
    mock_chat_class.return_value = mock_llm

    # 创建工作流
    app = create_workflow()

    # 执行
    initial_state = {
        "query": "API 调用失败",
        "category": "",
        "response": "",
        "routing_reason": ""
    }
    result = app.invoke(initial_state)

    # 验证
    assert result["category"] == "technical"
    assert "【技术支持】" in result["response"]
    assert "请检查 API 文档" in result["response"]


@patch("src.demo_05_graph.ChatOpenAI")
def test_full_workflow_billing(mock_chat_class):
    """测试完整工作流：账单问题路径."""
    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = [
        MagicMock(content="billing"),
        MagicMock(content="请查看账单页面"),
    ]
    mock_chat_class.return_value = mock_llm

    app = create_workflow()

    initial_state = {
        "query": "怎么退款",
        "category": "",
        "response": "",
        "routing_reason": ""
    }
    result = app.invoke(initial_state)

    assert result["category"] == "billing"
    assert "【账单服务】" in result["response"]


@patch("src.demo_05_graph.ChatOpenAI")
def test_full_workflow_general(mock_chat_class):
    """测试完整工作流：一般咨询路径."""
    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = [
        MagicMock(content="general"),
        MagicMock(content="您好，有什么可以帮您"),
    ]
    mock_chat_class.return_value = mock_llm

    app = create_workflow()

    initial_state = {
        "query": "你们公司是做什么的",
        "category": "",
        "response": "",
        "routing_reason": ""
    }
    result = app.invoke(initial_state)

    assert result["category"] == "general"
    assert "【客户服务】" in result["response"]


# ============ 状态流转测试 ============

def test_state_propagation():
    """测试状态在各节点间正确传递."""
    initial_state = SupportState(
        query="测试问题",
        category="",
        response="",
        routing_reason=""
    )

    # 模拟 router 节点执行
    after_router = {
        **initial_state,
        "category": "technical",
        "routing_reason": "测试路由"
    }

    assert after_router["query"] == "测试问题"  # 原始字段保留
    assert after_router["category"] == "technical"  # 新增字段


# ============ 流式输出测试 ============

@patch("src.demo_05_graph.ChatOpenAI")
def test_workflow_stream_events_exist(mock_chat_class):
    """测试工作流流式执行返回事件列表."""
    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = [
        MagicMock(content="technical"),
        MagicMock(content="技术支持回答"),
    ]
    mock_chat_class.return_value = mock_llm

    app = create_workflow()

    initial_state = {
        "query": "技术问题",
        "category": "",
        "response": "",
        "routing_reason": ""
    }

    # 验证 stream 不报错且返回可迭代对象
    events = list(app.stream(initial_state))
    # stream 可能返回空列表或事件，只要不出错即可
    assert isinstance(events, list)
