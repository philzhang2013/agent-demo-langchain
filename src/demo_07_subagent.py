"""LangChain 学习 Demo - 阶段7: Claude Code Subagent 代码审查

本 demo 演示 Claude Code 的 subagent 能力。
不同于前 6 个通过 Python 脚本直接调用 LLM 的 demo，
本 demo 运行在 Claude Code IDE 环境中，利用内置的 Agent (subagent) 工具
启动专门的 code-reviewer 子代理，对项目代码进行深度审查。

核心概念:
- Claude Code Skill: 定义可复用的 subagent 工作流指令
- Subagent: 将特定任务委托给具备专项能力的子 Agent 并行处理
- Agent Orchestration: 主模型负责决策、分发任务并聚合子 Agent 结果

使用方式:
1. 确保 .claude/skills/subagent-code-reviewer.md 已存在于 .claude/skills/ 目录
2. 在 Claude Code 对话中直接说:
     "请用 subagent 审查 src/demo_06_multi_agent.py"
   或调用快捷指令:
     /subagent-code-reviewer
3. Claude 会自动 spawn 一个 code-reviewer subagent，审查后返回结构化报告

可选进阶操作:
- 同时审查多个文件:
   "用 subagent 同时审查 demo_05_graph.py 和 demo_06_multi_agent.py"
- 让 reviewer 直接修复发现的关键问题:
   "审查 demo_06 并修复所有 Critical 问题"
"""

import sys


def run_cli():
    """运行 Demo 07 CLI 引导说明。"""
    print("\n🤖 Demo 07: Claude Code Subagent 代码审查")
    print("=" * 60)
    print("\n本 demo 展示 Claude Code 的 subagent 编排能力。")
    print("它不是一个独立的 Python LLM 脚本，而是运行在你的 IDE 中的 Skill。")
    print("\n使用方式:")
    print("  在 Claude Code 对话中直接说:")
    print('    "请用 code reviewer subagent 审查 src/demo_06_multi_agent.py"')
    print("\n或调用 Skill:")
    print("    /subagent-code-reviewer")
    print("\nClaude 会自动启动一个专门的 code-reviewer subagent")
    print("对目标文件进行深度代码审查并返回报告。\n")
    print("=" * 60)


if __name__ == "__main__":
    run_cli()
