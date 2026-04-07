"""LangChain 学习 Demo - 阶段4: 记忆 / 多轮对话

实现有状态的对话，LLM 能记住之前的聊天内容。
核心概念:
- ChatMessageHistory: 消息历史管理
- RunnableWithMessageHistory: 带历史记录的 Runnable 包装器
- Session ID: 区分不同对话会话
- PostgreSQL 持久化: 将对话历史存入数据库
"""

import os
import sys
import uuid

from dotenv import load_dotenv
from langchain_community.chat_message_histories import PostgresChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_openai import ChatOpenAI

load_dotenv()

# 配置
DATABASE_URL = os.getenv("DATABASE_URL")
LLM_MODEL = os.getenv("LLM_MODEL", "moonshot-v1-8k")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.moonshot.cn/v1")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.7"))

# 消息历史表名
HISTORY_TABLE_NAME = os.getenv("HISTORY_TABLE_NAME", "chat_history")


def create_chain():
    """创建带记忆功能的对话链路。"""
    model = ChatOpenAI(
        model=LLM_MODEL,
        api_key=os.getenv("MOONSHOT_API_KEY"),
        base_url=LLM_BASE_URL,
        temperature=LLM_TEMPERATURE,
    )

    # 定义 Prompt 模板，包含历史消息占位符
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个乐于助人的 AI 助手。请记住用户的偏好和之前的对话内容。"),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}"),
    ])

    # 基础链路
    chain = prompt | model

    return chain


def get_session_history(session_id: str):
    """获取指定会话的消息历史。

    Args:
        session_id: 会话唯一标识

    Returns:
        PostgresChatMessageHistory 实例
    """
    return PostgresChatMessageHistory(
        connection_string=DATABASE_URL,
        session_id=session_id,
        table_name=HISTORY_TABLE_NAME,
    )


def create_conversation_chain():
    """创建带历史记录功能的对话链路。"""
    chain = create_chain()

    # 使用 RunnableWithMessageHistory 包装，自动管理历史消息
    conversation_chain = RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="history",
    )

    return conversation_chain


def list_sessions():
    """列出所有会话 ID。"""
    import psycopg2

    try:
        conn = psycopg2.connect(DATABASE_URL)
        cursor = conn.cursor()
        cursor.execute(f"""
            SELECT DISTINCT session_id FROM {HISTORY_TABLE_NAME}
            ORDER BY MAX(created_at) DESC
            LIMIT 10;
        """)
        sessions = cursor.fetchall()
        cursor.close()
        conn.close()
        return [s[0] for s in sessions]
    except Exception as e:
        print(f"查询会话列表失败: {e}")
        return []


def run_cli():
    """运行记忆对话 CLI。"""
    api_key = os.getenv("MOONSHOT_API_KEY")
    if not api_key or api_key == "your_api_key_here":
        print("错误: 请先在 .env 文件中设置 MOONSHOT_API_KEY")
        sys.exit(1)

    if not DATABASE_URL:
        print("错误: 请先在 .env 文件中设置 DATABASE_URL")
        sys.exit(1)

    # 生成或恢复会话 ID
    session_id = os.getenv("SESSION_ID")
    if not session_id:
        session_id = str(uuid.uuid4())[:8]
        print(f"\n🆕 新会话 ID: {session_id}")
    else:
        print(f"\n📂 恢复会话 ID: {session_id}")

    print(f"💾 对话历史将保存到 PostgreSQL 表: {HISTORY_TABLE_NAME}")

    try:
        conversation = create_conversation_chain()
    except Exception as e:
        print(f"初始化失败: {e}")
        sys.exit(1)

    print("\n🤖 Kimi Memory Chat CLI 已启动")
    print("特殊命令:")
    print("  /new     - 开始新会话（生成新 session_id）")
    print("  /history - 查看当前会话历史")
    print("  /clear   - 清空当前会话历史")
    print("  exit     - 退出\n")

    while True:
        try:
            user_input = input("你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见!")
            break

        if not user_input:
            continue

        # 处理特殊命令
        if user_input == "/new":
            session_id = str(uuid.uuid4())[:8]
            print(f"\n🆕 开始新会话，ID: {session_id}\n")
            continue

        if user_input == "/history":
            history = get_session_history(session_id)
            messages = history.messages
            if not messages:
                print("\n📭 当前会话没有历史记录\n")
            else:
                print(f"\n📜 会话 {session_id} 历史记录 ({len(messages)} 条):")
                for msg in messages:
                    role = "用户" if msg.type == "human" else "AI"
                    print(f"  [{role}]: {msg.content[:50]}{'...' if len(msg.content) > 50 else ''}")
                print()
            continue

        if user_input == "/clear":
            history = get_session_history(session_id)
            history.clear()
            print("\n🗑️  会话历史已清空\n")
            continue

        if user_input.lower() in {"exit", "quit"}:
            print(f"\n💾 会话 ID {session_id} 已保存，下次可用 SESSION_ID={session_id} 恢复")
            print("再见!")
            break

        # 正常对话
        try:
            config = {"configurable": {"session_id": session_id}}
            response = conversation.invoke({"input": user_input}, config=config)
            print(f"Kimi: {response.content}\n")
        except Exception as e:
            print(f"请求出错: {e}\n")


if __name__ == "__main__":
    run_cli()
