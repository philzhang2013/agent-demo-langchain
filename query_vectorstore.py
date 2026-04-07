"""查询向量数据库示例"""

import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import ZhipuAIEmbeddings

load_dotenv()

INDEX_DIR = Path(__file__).parent / "faiss_index"


def get_embeddings():
    """创建 Embedding 模型客户端（使用智谱）。"""
    api_key = os.getenv("EMBEDDING_API_KEY")
    base_url = os.getenv("EMBEDDING_BASE_URL", "https://open.bigmodel.cn/api/paas/v4")
    model = os.getenv("EMBEDDING_MODEL", "embedding-3")

    return ZhipuAIEmbeddings(
        model=model,
        api_key=api_key,
        base_url=base_url,
    )


def query_vectorstore(query: str, k: int = 3):
    """查询向量数据库，返回最相似的 k 个文档。"""
    embeddings = get_embeddings()

    # 加载向量数据库
    vectorstore = FAISS.load_local(
        str(INDEX_DIR),
        embeddings,
        allow_dangerous_deserialization=True
    )

    # 方式1: 相似度搜索（返回 Document 列表）
    docs = vectorstore.similarity_search(query, k=k)

    print(f"\n🔍 查询: '{query}'")
    print(f"📊 找到 {len(docs)} 个相关文档:\n")

    for i, doc in enumerate(docs, 1):
        print(f"--- 结果 {i} ---")
        print(f"来源: {doc.metadata.get('source', '未知')}")
        print(f"内容: {doc.page_content[:200]}...")  # 只显示前200字符
        print()

    # 方式2: 带分数的相似度搜索
    print("\n📈 相似度分数:")
    docs_with_scores = vectorstore.similarity_search_with_score(query, k=k)
    for doc, score in docs_with_scores:
        print(f"  - 分数: {score:.4f} | 来源: {doc.metadata.get('source', '未知')}")

    return docs


if __name__ == "__main__":
    # 默认查询
    query_vectorstore("LangChain 是什么")
