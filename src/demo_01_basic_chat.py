"""LangChain 学习 Demo - 阶段1: 基础 Chat CLI

使用 Moonshot (Kimi) API 实现一个命令行对话机器人。
核心概念:
- ChatModel: 封装 LLM 调用
- PromptTemplate: 结构化提示词模板
- StrOutputParser: 将模型输出解析为字符串
- LCEL (LangChain Expression Language): 用管道符 | 拼接组件
"""

import os
import sys

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

load_dotenv()


def create_chain(system_prompt: str = "你是一个乐于助人的 AI 助手。"):
    """创建基础 Chat 链路。

    Args:
        system_prompt: 系统提示词，用于设定 AI 角色。

    Returns:
        可执行的 Runnable 链路。
    """
    model = ChatOpenAI(
        model="moonshot-v1-8k",
        api_key=os.getenv("MOONSHOT_API_KEY"),
        base_url="https://api.moonshot.cn/v1",
        temperature=0.7,
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{input}"),
        ]
    )

    chain = prompt | model | StrOutputParser()
    return chain


def run_cli():
    """运行命令行交互循环。"""
    api_key = os.getenv("MOONSHOT_API_KEY")
    if not api_key or api_key == "your_api_key_here":
        print("错误: 请先在 .env 文件中设置 MOONSHOT_API_KEY")
        sys.exit(1)

    chain = create_chain()
    print("\n🤖 Kimi Chat CLI 已启动")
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
            response = chain.invoke({"input": user_input})
            print(f"Kimi: {response}\n")
        except Exception as e:
            print(f"请求出错: {e}\n")


if __name__ == "__main__":
    run_cli()
