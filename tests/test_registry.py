import json

import pytest

from advanced_tool_use.config import Settings, ToolSearchMode
from advanced_tool_use.registry import (
    CODE_EXECUTION_TOOL_TYPE,
    ToolDefinitionError,
    ToolRegistry,
    ToolSpec,
)
from advanced_tool_use.tools.catalog import build_registry

SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}},
    "required": ["city"],
    "additionalProperties": False,
}


def spec(**kw: object) -> ToolSpec:
    base: dict[str, object] = {
        "name": "get_weather",
        "description": "Weather for a city",
        "input_schema": SCHEMA,
        "handler": lambda a: {"city": a["city"], "temp": 21},
    }
    base.update(kw)
    return ToolSpec(**base)  # type: ignore[arg-type]


def test_rejects_bad_name() -> None:
    with pytest.raises(ToolDefinitionError, match="must match"):
        spec(name="github.createPullRequest")


def test_rejects_invalid_input_example() -> None:
    with pytest.raises(ToolDefinitionError, match="input_examples\\[0\\]"):
        spec(input_examples=({"city": "Paris", "unit": "kelvin"},))


def test_rejects_programmatic_tool_that_needs_approval() -> None:
    with pytest.raises(ToolDefinitionError, match="approval"):
        spec(programmatic=True, requires_approval=True)


def test_duplicate_names_rejected() -> None:
    reg = ToolRegistry([spec()])
    with pytest.raises(ToolDefinitionError, match="duplicate"):
        reg.register(spec())


def test_api_shape_with_all_features() -> None:
    reg = ToolRegistry(
        [
            spec(name="loaded", programmatic=True),
            spec(name="hidden", defer_loading=True, input_examples=({"city": "Pune"},)),
        ]
    )
    tools = reg.api_tools(ToolSearchMode.REGEX, programmatic_tool_calling=True)
    by_name = {t["name"]: t for t in tools}
    assert by_name["tool_search_tool_regex"]["type"] == "tool_search_tool_regex_20251119"
    assert by_name["code_execution"]["type"] == CODE_EXECUTION_TOOL_TYPE
    assert by_name["loaded"]["allowed_callers"] == [CODE_EXECUTION_TOOL_TYPE]
    assert "defer_loading" not in by_name["loaded"]
    assert by_name["hidden"]["defer_loading"] is True
    assert by_name["hidden"]["input_examples"] == [{"city": "Pune"}]
    # Search tool itself must never be deferred.
    assert "defer_loading" not in by_name["tool_search_tool_regex"]


def test_search_off_loads_everything_and_ptc_off_drops_code_execution() -> None:
    reg = ToolRegistry([spec(name="a", programmatic=True), spec(name="b", defer_loading=True)])
    tools = reg.api_tools(ToolSearchMode.OFF, programmatic_tool_calling=False)
    assert [t["name"] for t in tools] == ["a", "b"]
    assert all("defer_loading" not in t and "allowed_callers" not in t for t in tools)


def test_all_deferred_is_an_error() -> None:
    reg = ToolRegistry([spec(defer_loading=True)])
    with pytest.raises(ToolDefinitionError, match="up front"):
        reg.api_tools(ToolSearchMode.CUSTOM, programmatic_tool_calling=False)


def test_execute_validates_and_serializes() -> None:
    reg = ToolRegistry([spec()])
    ok = reg.execute("get_weather", {"city": "Paris"})
    assert not ok.is_error and json.loads(str(ok.content)) == {"city": "Paris", "temp": 21}

    bad = reg.execute("get_weather", {"unit": "c"})
    assert bad.is_error and "city" in str(bad.content)

    unknown = reg.execute("nope", {})
    assert unknown.is_error


def test_execute_turns_exceptions_into_error_results() -> None:
    def boom(_: object) -> None:
        raise RuntimeError("db down")

    reg = ToolRegistry([spec(handler=boom)])
    out = reg.execute("get_weather", {"city": "Paris"})
    assert out.is_error and "db down" in str(out.content)
    assert out.to_block("toolu_1") == {
        "type": "tool_result",
        "tool_use_id": "toolu_1",
        "content": out.content,
        "is_error": True,
    }


def test_demo_catalog_is_valid_in_every_mode() -> None:
    for mode in ToolSearchMode:
        reg = build_registry(Settings(tool_search=mode))
        tools = reg.api_tools(mode, programmatic_tool_calling=True)
        loaded = [t for t in tools if "defer_loading" not in t]
        assert loaded, mode
        if mode is not ToolSearchMode.OFF:
            # Keep 3-5 most used tools loaded; the long tail is deferred.
            custom = [t for t in loaded if "input_schema" in t]
            assert 3 <= len(custom) <= 5, mode
