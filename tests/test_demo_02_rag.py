"""Tests for demo_02_rag."""

from pathlib import Path
from unittest.mock import MagicMock, patch

from src.demo_02_rag import (
    create_rag_chain,
    format_docs,
    get_or_build_vectorstore,
    run_cli,
)


def test_format_docs_joins_contents():
    """format_docs 应将文档内容用双换行连接。"""
    doc1 = MagicMock(page_content="第一段")
    doc2 = MagicMock(page_content="第二段")
    result = format_docs([doc1, doc2])
    assert result == "第一段\n\n第二段"


@patch("src.demo_02_rag.FAISS")
@patch("src.demo_02_rag.DirectoryLoader")
@patch("src.demo_02_rag.RecursiveCharacterTextSplitter")
def test_build_vectorstore_creates_index(mock_splitter_cls, mock_loader_cls, mock_faiss):
    """build_vectorstore 应加载文档、切分并保存 FAISS 索引。"""
    from src.demo_02_rag import build_vectorstore

    mock_doc = MagicMock(page_content="测试内容")
    mock_loader = MagicMock()
    mock_loader.load.return_value = [mock_doc]
    mock_loader_cls.return_value = mock_loader

    mock_splitter = MagicMock()
    mock_splitter.split_documents.return_value = [mock_doc]
    mock_splitter_cls.return_value = mock_splitter

    mock_vs = MagicMock()
    mock_faiss.from_documents.return_value = mock_vs

    data_dir = Path("/fake/data")
    index_dir = Path("/fake/index")
    embeddings = MagicMock()

    result = build_vectorstore(data_dir, index_dir, embeddings)

    mock_loader_cls.assert_called_once()
    mock_faiss.from_documents.assert_called_once()
    mock_vs.save_local.assert_called_once_with(str(index_dir))
    assert result == mock_vs


@patch("src.demo_02_rag.FAISS.load_local")
def test_load_vectorstore_loads_existing(mock_load_local):
    """load_vectorstore 应从本地目录加载已有索引。"""
    from src.demo_02_rag import load_vectorstore

    mock_vs = MagicMock()
    mock_load_local.return_value = mock_vs

    index_dir = Path("/fake/index")
    embeddings = MagicMock()
    result = load_vectorstore(index_dir, embeddings)

    mock_load_local.assert_called_once_with(
        str(index_dir), embeddings, allow_dangerous_deserialization=True
    )
    assert result == mock_vs


@patch("src.demo_02_rag.OpenAIEmbeddings")
@patch("src.demo_02_rag.ChatOpenAI")
@patch("src.demo_02_rag.get_or_build_vectorstore")
def test_create_rag_chain_returns_runnable(mock_get_vs, mock_chat, mock_emb):
    """create_rag_chain 应返回可执行的 Runnable 链路。"""
    mock_vs = MagicMock()
    mock_vs.as_retriever.return_value = MagicMock()
    mock_get_vs.return_value = mock_vs

    chain = create_rag_chain(mock_vs)
    assert chain is not None
    assert callable(chain.invoke)


@patch("src.demo_02_rag.os.getenv")
@patch("src.demo_02_rag.get_embeddings")
@patch("src.demo_02_rag.get_or_build_vectorstore")
@patch("src.demo_02_rag.create_rag_chain")
@patch("builtins.input", side_effect=["LangChain 是什么", "exit"])
def test_run_cli_exits_on_exit(
    mock_input, mock_create_chain, mock_get_vs, mock_get_emb, mock_getenv, capsys
):
    """run_cli 应在用户输入 exit 时正常退出。"""
    mock_getenv.return_value = "fake_key"
    mock_get_emb.return_value = MagicMock()
    mock_vs = MagicMock()
    mock_get_vs.return_value = mock_vs

    mock_chain = MagicMock()
    mock_chain.invoke.return_value = "LangChain 是一个编排框架。"
    mock_create_chain.return_value = mock_chain

    run_cli()

    captured = capsys.readouterr()
    assert "Kimi RAG CLI 已启动" in captured.out
    assert "LangChain 是一个编排框架。" in captured.out
    mock_chain.invoke.assert_called_once_with("LangChain 是什么")
