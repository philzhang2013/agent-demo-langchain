"""清理 PostgreSQL 中的向量数据"""

import os
import psycopg2
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:123456@127.0.0.1:5432/postgres"
)
COLLECTION_NAME = "langchain_docs"


def clear_collection():
    """删除指定的向量集合。"""
    try:
        conn = psycopg2.connect(DATABASE_URL)
        cursor = conn.cursor()

        # 删除 embeddings
        cursor.execute("""
            DELETE FROM langchain_pg_embedding
            WHERE collection_id IN (
                SELECT uuid FROM langchain_pg_collection WHERE name = %s
            );
        """, (COLLECTION_NAME,))

        # 删除 collection
        cursor.execute(
            "DELETE FROM langchain_pg_collection WHERE name = %s;",
            (COLLECTION_NAME,)
        )

        conn.commit()
        print(f"集合 '{COLLECTION_NAME}' 已清理")
        cursor.close()
        conn.close()
    except Exception as e:
        print(f"清理失败（可能集合不存在）: {e}")


if __name__ == "__main__":
    clear_collection()
