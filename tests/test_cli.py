import json

import pytest

from advanced_tool_use.cli import main


def test_tools_command_prints_tools_array(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["tools"]) == 0
    tools = json.loads(capsys.readouterr().out)
    assert any(t.get("defer_loading") for t in tools)


def test_bad_config_exits_2(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ATU_TOOL_SEARCH", "vector")
    assert main(["tools"]) == 2
