"""LangChain 学习 Demo - 阶段2: RAG (检索增强生成) - PostgreSQL 版本

使用 PostgreSQL + pgvector 存储向量，替代本地 FAISS。
需要:
1. PostgreSQL 数据库
2. pgvector 扩展 (CREATE EXTENSION vector;)
3. 连接字符串: DATABASE_URL
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.vectorstores import PGVector
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_community.embeddings import ZhipuAIEmbeddings
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# PostgreSQL 连接字符串
DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise ValueError("错误: 请先在 .env 文件中设置 DATABASE_URL")

# 从环境变量读取配置
DATA_DIR = Path(os.getenv("DATA_DIR", str(Path(__file__).parent.parent / "data")))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "langchain_docs")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))
SEARCH_K = int(os.getenv("SEARCH_K", "3"))

# LLM 配置
LLM_MODEL = os.getenv("LLM_MODEL", "moonshot-v1-8k")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.moonshot.cn/v1")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.7"))

# RAG Prompt 模板
DEFAULT_RAG_TEMPLATE = """你是一个知识问答助手。请严格根据以下上下文回答问题。
如果上下文中没有相关信息，请明确说明"根据已知信息无法回答"。

上下文:
{context}

问题: {question}

回答:"""
RAG_TEMPLATE = os.getenv("RAG_TEMPLATE", DEFAULT_RAG_TEMPLATE)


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


def build_vectorstore(data_dir: Path, embeddings):
    """加载文档、切分、向量化并保存到 PostgreSQL。"""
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
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(docs)
    for i, chunk in enumerate(chunks):
        preview = chunk.page_content.replace("\n", " ")[:120]
        print(f"  chunk[{i}] len={len(chunk.page_content)} preview={preview!r}...")
    print(
        f"切分为 {len(chunks)} 个文本块，开始生成向量并存储到 PostgreSQL..."ß
    )

    # 使用 PGVector 存储向量
    vectorstore = PGVector.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        connection_string=DATABASE_URL,
        pre_delete_collection=False,  # 设为 True 会清空旧数据
    )
    print(f"向量已保存到 PostgreSQL 表: {COLLECTION_NAME}")
    return vectorstore


def load_vectorstore(embeddings):
    """从 PostgreSQL 加载已有向量存储。"""
    print(f"正在从 PostgreSQL 加载已有向量...")
    return PGVector(
        connection_string=DATABASE_URL,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
    )


def check_collection_exists():
    """检查 PostgreSQL 中是否已有向量数据。"""
    import psycopg2
    try:
        conn = psycopg2.connect(DATABASE_URL)
        cursor = conn.cursor()
        # 检查 langchain_pg_collection 表中是否有我们的 collection
        cursor.execute(
            "SELECT EXISTS (SELECT 1 FROM langchain_pg_collection WHERE name = %s);",
            (COLLECTION_NAME,)
        )
        exists = cursor.fetchone()[0]
        cursor.close()
        conn.close()
        return exists
    except Exception:
        return False


def get_or_build_vectorstore(data_dir: Path, embeddings):
    """如果 PostgreSQL 中有数据则加载，否则重新构建。"""
    if check_collection_exists():
        print(f"找到已有集合 '{COLLECTION_NAME}'，加载中...")
        return load_vectorstore(embeddings)
    else:
        print("PostgreSQL 中没有找到现有向量，开始构建...")
        return build_vectorstore(data_dir, embeddings)


def format_docs(docs):
    """将检索到的文档片段格式化为字符串。"""
    return "\n\n".join(doc.page_content for doc in docs)


def create_rag_chain(vectorstore):
    """创建 RAG 问答链路。"""
    model = ChatOpenAI(
        model=LLM_MODEL,
        api_key=os.getenv("MOONSHOT_API_KEY"),
        base_url=LLM_BASE_URL,
        temperature=LLM_TEMPERATURE,
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": SEARCH_K})

    prompt = ChatPromptTemplate.from_template(RAG_TEMPLATE)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | model
        | StrOutputParser()
    )
    return rag_chain


def init_database():
    """初始化数据库，创建 pgvector 扩展。"""
    import psycopg2

    print("检查 PostgreSQL pgvector 扩展...")
    try:
        conn = psycopg2.connect(DATABASE_URL)
        cursor = conn.cursor()

        # 检查扩展是否存在
        cursor.execute("SELECT * FROM pg_extension WHERE extname = 'vector';")
        if not cursor.fetchone():
            print("创建 pgvector 扩展...")
            cursor.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            conn.commit()
            print("pgvector 扩展创建成功！")
        else:
            print("pgvector 扩展已存在")

        cursor.close()
        conn.close()
    except Exception as e:
        print(f"数据库初始化失败: {e}")
        print("请确保:")
        print("  1. PostgreSQL 服务已启动")
        print("  2. DATABASE_URL 配置正确")
        print("  3. 已安装 pgvector 扩展 (https://github.com/pgvector/pgvector)")
        sys.exit(1)


def run_cli():
    """运行 RAG 命令行交互循环。"""
    api_key = os.getenv("MOONSHOT_API_KEY")
    if not api_key or api_key == "your_api_key_here":
        print("错误: 请先在 .env 文件中设置 MOONSHOT_API_KEY")
        sys.exit(1)

    if not DATA_DIR.exists():
        print(f"错误: 数据目录 {DATA_DIR} 不存在，请先创建并放入文档。")
        sys.exit(1)

    # 初始化数据库
    init_database()

    try:
        embeddings = get_embeddings()
        vectorstore = get_or_build_vectorstore(DATA_DIR, embeddings)
        chain = create_rag_chain(vectorstore)
    except Exception as e:
        print(f"初始化失败: {e}")
        sys.exit(1)

    print("\n🤖 Kimi RAG CLI 已启动 (PostgreSQL 版本)")
    print(f"数据库: {DATABASE_URL.split('@')[1] if '@' in DATABASE_URL else DATABASE_URL}")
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
