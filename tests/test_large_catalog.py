from advanced_tool_use.config import Settings, ToolSearchMode
from advanced_tool_use.tools.catalog import DEFERRED_TOOLS, PROGRAMMATIC_TOOLS, build_registry
from advanced_tool_use.tools.large_catalog import large_catalog_tools, plural


def test_large_catalog_is_large_unique_and_valid() -> None:
    tools = large_catalog_tools()
    names = [t.name for t in tools]
    assert len(tools) >= 300
    assert len(set(names)) == len(names)
    demo = {t.name for t in [*PROGRAMMATIC_TOOLS, *DEFERRED_TOOLS]}
    assert not demo & set(names)
    assert all(t.defer_loading for t in tools)
    writes = [t for t in tools if any(v in t.name for v in ("_create_", "_update_", "_delete_"))]
    assert writes and all(t.requires_approval for t in writes)


def test_every_large_tool_runs_offline() -> None:
    reg = build_registry(Settings(catalog="large"))
    for spec in large_catalog_tools():
        props = spec.input_schema["properties"]
        args: dict[str, object] = {}
        for req in spec.input_schema.get("required", []):
            args[req] = "x" if props[req]["type"] == "string" else 1
        outcome = reg.execute(spec.name, args)
        assert not outcome.is_error, (spec.name, outcome.content)


def test_baseline_sends_everything_and_advanced_defers() -> None:
    reg = build_registry(Settings(catalog="large"))
    baseline = reg.api_tools(ToolSearchMode.OFF, False, input_examples=False)
    assert len(baseline) == len(reg)
    assert not any("defer_loading" in t or "input_examples" in t for t in baseline)
    advanced = reg.api_tools(ToolSearchMode.BM25, True, input_examples=True)
    loaded = [t for t in advanced if not t.get("defer_loading")]
    assert len(loaded) <= 6
    assert any("input_examples" in t for t in advanced)


def test_plural() -> None:
    assert [plural(w) for w in ("issue", "opportunity", "box", "key")] == [
        "issues",
        "opportunities",
        "boxes",
        "keys",
    ]
