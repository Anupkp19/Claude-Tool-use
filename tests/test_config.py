import pytest

from advanced_tool_use.config import ConfigError, Settings, ToolSearchMode


def test_defaults() -> None:
    s = Settings.from_env({})
    assert s.model == "claude-opus-5-5"
    assert s.tool_search is ToolSearchMode.BM25
    assert s.programmatic_tool_calling is True
    assert s.refusal_fallback is True


def test_overrides() -> None:
    s = Settings.from_env(
        {
            "ATU_MODEL": "claude-sonnet-5-5",
            "ATU_TOOL_SEARCH": "Custom",
            "ATU_PROGRAMMATIC_TOOL_CALLING": "false",
            "ATU_MAX_TOKENS": "4096",
            "ATU_EFFORT": "medium",
            "ATU_LOG_FORMAT": "json",
        }
    )
    assert s.model == "claude-sonnet-5-5"
    assert s.tool_search is ToolSearchMode.CUSTOM
    assert s.programmatic_tool_calling is False
    assert s.max_tokens == 4096
    assert s.effort == "medium"
    assert s.log_format == "json"


@pytest.mark.parametrize(
    "env",
    [
        {"ATU_TOOL_SEARCH": "vector"},
        {"ATU_MAX_TOKENS": "lots"},
        {"ATU_MAX_TOKENS": "0"},
        {"ATU_EFFORT": "extreme"},
        {"ATU_REFUSAL_FALLBACK": "maybe"},
        {"ATU_TOOL_TIMEOUT_S": "-1"},
    ],
)
def test_invalid_values_raise(env: dict[str, str]) -> None:
    with pytest.raises(ConfigError):
        Settings.from_env(env)
