"""Tests for demo_01_basic_chat."""

from unittest.mock import MagicMock, patch

from src.demo_01_basic_chat import create_chain, run_cli


@patch("src.demo_01_basic_chat.ChatOpenAI")
def test_create_chain_returns_runnable(mock_chat_class):
    """create_chain 应返回一个可调用对象。"""
    mock_model = MagicMock()
    mock_chat_class.return_value = mock_model
    chain = create_chain()
    assert chain is not None
    assert callable(chain.invoke)


@patch("src.demo_01_basic_chat.ChatOpenAI")
def test_create_chain_uses_moonshot_config(mock_chat_class):
    """create_chain 应使用 Moonshot (Kimi) 的配置参数初始化模型。"""
    mock_model = MagicMock()
    mock_chat_class.return_value = mock_model

    create_chain(system_prompt="你是一个程序员。")

    call_kwargs = mock_chat_class.call_args.kwargs
    assert call_kwargs["model"] == "moonshot-v1-8k"
    assert call_kwargs["base_url"] == "https://api.moonshot.cn/v1"
    assert call_kwargs["temperature"] == 0.7


@patch("src.demo_01_basic_chat.os.getenv")
@patch("src.demo_01_basic_chat.create_chain")
@patch("builtins.input", side_effect=["你好", "exit"])
def test_run_cli_exits_on_exit(mock_input, mock_create_chain, mock_getenv, capsys):
    """run_cli 应在用户输入 exit 时正常退出。"""
    mock_getenv.return_value = "fake_key"
    mock_chain = MagicMock()
    mock_chain.invoke.return_value = "你好！"
    mock_create_chain.return_value = mock_chain

    run_cli()

    captured = capsys.readouterr()
    assert "Kimi Chat CLI 已启动" in captured.out
    assert "Kimi: 你好！" in captured.out
    mock_chain.invoke.assert_called_once_with({"input": "你好"})
