"""LangChain 学习 Demo - 阶段2: RAG (检索增强生成)

使用本地文档构建向量知识库，通过检索增强生成回答。
核心概念:
- Document Loader: 加载本地文件
- Text Splitter: 将长文档切分为适合向量化的小块
- VectorStore (FAISS): 存储和检索向量
- Retriever: 根据用户问题召回最相关的文档片段
- LCEL: 将检索和生成拼装成完整链路
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_community.embeddings import ZhipuAIEmbeddings
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

DATA_DIR = Path(__file__).parent.parent / "data"
INDEX_DIR = Path(__file__).parent.parent / "faiss_index"


def get_embeddings():
    """创建用于向量化的 Embedding 模型客户端（使用智谱）。"""
    api_key = os.getenv("EMBEDDING_API_KEY")
    base_url = os.getenv("EMBEDDING_BASE_URL", "https://open.bigmodel.cn/api/paas/v4")
    model = os.getenv("EMBEDDING_MODEL", "embedding-3")

    if not api_key:
        raise ValueError("错误: 请先在 .env 文件中设置 EMBEDDING_API_KEY")

    return ZhipuAIEmbeddings(
        model=model,
        api_key=api_key,
        base_url=base_url,
    )


def build_vectorstore(data_dir: Path, index_dir: Path, embeddings):
    """加载文档、切分、向量化并保存索引。"""
    print(f"正在从 {data_dir} 加载文档...")
    loader = DirectoryLoader(
        str(data_dir),
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    docs = loader.load()

    if not docs:
        raise ValueError(
            f"在 {data_dir} 中没有找到 .txt 文档，请先放入一些文档。"
        )

    print(f"共加载 {len(docs)} 个文档，开始切分...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)
    print(
        f"切分为 {len(chunks)} 个文本块，开始生成向量索引（可能需要一些时间）..."
    )

    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(str(index_dir))
    print(f"索引已保存到 {index_dir}")
    return vectorstore


def load_vectorstore(index_dir: Path, embeddings):
    """从本地加载已有索引。"""
    print(f"正在从 {index_dir} 加载已有索引...")
    return FAISS.load_local(
        str(index_dir), embeddings, allow_dangerous_deserialization=True
    )


def get_or_build_vectorstore(data_dir: Path, index_dir: Path, embeddings):
    """如果存在索引则加载，否则重新构建。"""
    if index_dir.exists() and any(index_dir.iterdir()):
        return load_vectorstore(index_dir, embeddings)
    return build_vectorstore(data_dir, index_dir, embeddings)


def format_docs(docs):
    """将检索到的文档片段格式化为字符串。"""
    return "\n\n".join(doc.page_content for doc in docs)


def create_rag_chain(vectorstore):
    """创建 RAG 问答链路。"""
    model = ChatOpenAI(
        model="moonshot-v1-8k",
        api_key=os.getenv("MOONSHOT_API_KEY"),
        base_url="https://api.moonshot.cn/v1",
        temperature=0.7,
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    template = """你是一个知识问答助手。请严格根据以下上下文回答问题。
如果上下文中没有相关信息，请明确说明"根据已知信息无法回答"。

上下文:
{context}

问题: {question}

回答:"""

    prompt = ChatPromptTemplate.from_template(template)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | model
        | StrOutputParser()
    )
    return rag_chain


def run_cli():
    """运行 RAG 命令行交互循环。"""
    api_key = os.getenv("MOONSHOT_API_KEY")
    if not api_key or api_key == "your_api_key_here":
        print("错误: 请先在 .env 文件中设置 MOONSHOT_API_KEY")
        sys.exit(1)

    if not DATA_DIR.exists():
        print(f"错误: 数据目录 {DATA_DIR} 不存在，请先创建并放入文档。")
        sys.exit(1)

    try:
        embeddings = get_embeddings()
        vectorstore = get_or_build_vectorstore(DATA_DIR, INDEX_DIR, embeddings)
        chain = create_rag_chain(vectorstore)
    except Exception as e:
        print(f"初始化失败: {e}")
        sys.exit(1)

    print("\n🤖 Kimi RAG CLI 已启动")
    print(f"数据目录: {DATA_DIR}")
    print("输入 'exit' 或 'quit' 退出对话\n")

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

        try:
            response = chain.invoke(user_input)
            print(f"Kimi: {response}\n")
        except Exception as e:
            print(f"请求出错: {e}\n")


if __name__ == "__main__":
    run_cli()
