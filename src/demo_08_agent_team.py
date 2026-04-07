"""LangChain 学习 Demo - 阶段8: Claude Code Agent Team 周末出行规划

本 demo 演示 Claude Code 的并行 Agent Team 能力。
不同于前 6 个通过 Python 脚本直接调用 LLM 的 demo，也不同于 demo_07 的单个 subagent，
本 demo 在 Claude Code IDE 环境中启动多个 subagent 并行工作，最后汇总结果。

核心概念:
- Claude Code Skill: 定义可复用的多 subagent 工作流指令
- Agent Team: 多个具备不同专长的 subagent 并行处理任务
- Parallel Orchestration: 主模型同时分发任务并等待所有结果后汇总

使用方式:
1. 确保 .claude/skills/travel-planning-team.md 已存在于 .claude/skills/ 目录
2. 在 Claude Code 对话中直接说:
     "帮我规划一下杭州的周末出行"
   或调用快捷指令:
     /travel-planning-team 杭州
3. Claude 会自动 spawn 3 个 subagent（美食探员、景点向导、住宿管家）并行工作
4. 最后汇总生成一份完整的《杭州周末出行攻略》
"""

import sys


def run_cli():
    """运行 Demo 08 CLI 引导说明。"""
    print("\n🤖 Demo 08: Claude Code Agent Team - 周末出行规划")
    print("=" * 60)
    print("\n本 demo 展示 Claude Code 的并行 Agent Team 能力。")
    print("它不是一个独立的 Python LLM 脚本，而是运行在你的 IDE 中的 Skill。")
    print("\n使用方式:")
    print("  在 Claude Code 对话中直接说:")
    print('    "帮我规划一下杭州的周末出行"')
    print("\n或调用 Skill:")
    print("    /travel-planning-team 杭州")
    print("\nClaude 会自动启动 3 个专业 subagent:")
    print("  1. 美食探员   → 推荐当地特色菜肴和餐厅")
    print("  2. 景点向导   → 推荐必去景点和游览路线")
    print("  3. 住宿管家   → 推荐住宿区域和交通便利性")
    print("\n然后由主 Agent 汇总成一份完整的周末出行攻略。\n")
    print("=" * 60)


if __name__ == "__main__":
    run_cli()
