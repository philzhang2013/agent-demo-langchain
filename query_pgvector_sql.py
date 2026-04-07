"""直接在 PostgreSQL 中查询向量相似度"""

import os
import psycopg2
from dotenv import load_dotenv
from langchain_community.embeddings import ZhipuAIEmbeddings

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:123456@127.0.0.1:5432/postgres")
COLLECTION_NAME = "langchain_docs"


def get_embeddings():
    api_key = os.getenv("EMBEDDING_API_KEY")
    return ZhipuAIEmbeddings(
        model=os.getenv("EMBEDDING_MODEL", "embedding-3"),
        api_key=api_key,
        base_url=os.getenv("EMBEDDING_BASE_URL", "https://open.bigmodel.cn/api/paas/v4"),
    )


def search_similar(query: str, top_k: int = 3):
    """用 SQL 查询相似向量"""
    # 1. 将查询文本转为向量
    embeddings = get_embeddings()
    query_vector = embeddings.embed_query(query)

    # 2. 转换为 pgvector 格式 [x,y,z,...]
    vector_str = "[" + ",".join(str(x) for x in query_vector) + "]"

    # 3. 执行 SQL 查询
    conn = psycopg2.connect(DATABASE_URL)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            e.uuid,
            LEFT(e.document, 100) as content_preview,
            e.cmetadata->>'source' as source,
            e.embedding <-> %s as distance
        FROM langchain_pg_embedding e
        JOIN langchain_pg_collection c ON e.collection_id = c.uuid
        WHERE c.name = %s
        ORDER BY e.embedding <-> %s
        LIMIT %s;
    """, (vector_str, COLLECTION_NAME, vector_str, top_k))

    results = cursor.fetchall()
    cursor.close()
    conn.close()

    # 4. 显示结果
    print(f"\n🔍 查询: '{query}'")
    print(f"🎯 向量维度: {len(query_vector)}")
    print(f"📊 Top {top_k} 结果:\n")

    for i, (uuid, content, source, distance) in enumerate(results, 1):
        print(f"--- 结果 {i} (距离: {distance:.4f}) ---")
        print(f"来源: {source}")
        print(f"内容: {content}...\n")

    return results


if __name__ == "__main__":
    # 测试查询
    search_similar("LangChain 是什么", top_k=3)
