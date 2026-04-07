"""Tests for demo_08_agent_team."""

import sys
from io import StringIO

from src.demo_08_agent_team import run_cli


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

    assert "Demo 08" in output
    assert "Agent Team" in output or "agent team" in output.lower()
    assert "travel-planning-team" in output
    assert "美食探员" in output
    assert "景点向导" in output
    assert "住宿管家" in output
