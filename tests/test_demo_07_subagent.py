"""Tests for demo_07_subagent."""

import sys
from io import StringIO

from src.demo_07_subagent import run_cli


def test_run_cli_outputs_instructions():
    """验证 CLI 输出包含必要的使用说明。"""
    captured_output = StringIO()
    original_stdout = sys.stdout
    sys.stdout = captured_output

    try:
        run_cli()
    finally:
        sys.stdout = original_stdout

    output = captured_output.getvalue()

    assert "Demo 07" in output
    assert "subagent" in output.lower()
    assert "src/demo_06_multi_agent.py" in output
    assert "skill" in output.lower() or "Skill" in output
