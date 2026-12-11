import time
from types import SimpleNamespace

import pytest

from advanced_tool_use.agent import REFUSAL_FALLBACK_BETA, AgentError, ToolAgent
from advanced_tool_use.config import Settings, ToolSearchMode
from advanced_tool_use.registry import ToolRegistry, ToolSpec
from advanced_tool_use.tools.catalog import build_registry
from conftest import FakeMessages, response, text, tool_use


def make_agent(api: FakeMessages, settings: Settings, **kw: object) -> ToolAgent:
    return ToolAgent(build_registry(settings), settings, messages_api=api, **kw)  # type: ignore[arg-type]


def test_single_turn_request_shape(settings: Settings) -> None:
    api = FakeMessages(response("end_turn", text("Hello")))
    result = make_agent(api, settings).run("hi")

    assert result.completed and result.text == "Hello" and result.iterations == 1
    req = api.calls[0]
    assert req["model"] == "claude-opus-5-5"
    assert req["thinking"] == {"type": "adaptive"}
    assert req["output_config"] == {"effort": "high"}
    assert req["betas"] == [REFUSAL_FALLBACK_BETA] and req["fallbacks"] == "default"
    assert req["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "tool search" in req["system"][0]["text"]
    assert "code execution" in req["system"][0]["text"]
    assert "container" not in req


def test_fallback_can_be_disabled() -> None:
    s = Settings(refusal_fallback=False)
    api = FakeMessages(response("end_turn", text("ok")))
    make_agent(api, s).run("hi")
    assert "betas" not in api.calls[0] and "fallbacks" not in api.calls[0]


def test_programmatic_calls_carry_container_and_only_tool_results(settings: Settings) -> None:
    server_block = SimpleNamespace(
        type="server_tool_use", id="srvtoolu_1", name="code_execution", input={"code": "..."}
    )
    api = FakeMessages(
        response(
            "tool_use",
            server_block,
            tool_use(
                "toolu_a",
                "get_team_members",
                {"department": "engineering"},
                caller="code_execution_20260120",
            ),
            tool_use(
                "toolu_b", "get_budget_by_level", {"level": "L5"}, caller="code_execution_20260120"
            ),
            container="container_123",
        ),
        response("end_turn", text("Two people are over budget.")),
    )
    result = make_agent(api, settings).run("who is over budget?")

    assert result.completed
    second = api.calls[1]
    assert second["container"] == "container_123"
    last_user = second["messages"][-1]
    assert last_user["role"] == "user"
    assert [b["type"] for b in last_user["content"]] == ["tool_result", "tool_result"]
    assert [b["tool_use_id"] for b in last_user["content"]] == ["toolu_a", "toolu_b"]
    assert {r.caller for r in result.tool_calls} == {"code_execution_20260120"}
    # Assistant turn is echoed unchanged, server block included.
    assert second["messages"][1]["content"][0] is server_block


def test_container_is_kept_when_a_later_response_has_none(settings: Settings) -> None:
    api = FakeMessages(
        response("pause_turn", text("working"), container="container_9"),
        response("tool_use", tool_use("t1", "get_budget_by_level", {"level": "L3"})),
        response("end_turn", text("done")),
    )
    make_agent(api, settings).run("go")
    assert api.calls[1]["container"] == "container_9"
    assert api.calls[2]["container"] == "container_9"


def test_pause_turn_resends_without_extra_user_message(settings: Settings) -> None:
    api = FakeMessages(response("pause_turn", text("...")), response("end_turn", text("done")))
    result = make_agent(api, settings).run("go")
    assert result.text == "done"
    assert [m["role"] for m in api.calls[1]["messages"]] == ["user", "assistant"]


def test_invalid_tool_input_becomes_error_result(settings: Settings) -> None:
    api = FakeMessages(
        response("tool_use", tool_use("t1", "get_budget_by_level", {"level": "L99"})),
        response("end_turn", text("sorry")),
    )
    result = make_agent(api, settings).run("go")
    block = api.calls[1]["messages"][-1]["content"][0]
    assert block["is_error"] is True
    assert result.tool_calls[0].is_error


def test_approval_gate_declines_by_default(settings: Settings) -> None:
    api = FakeMessages(
        response("tool_use", tool_use("t1", "create_ticket", {"title": "Checkout 502s"})),
        response("end_turn", text("I could not create it.")),
    )
    make_agent(api, settings).run("open a ticket")
    block = api.calls[1]["messages"][-1]["content"][0]
    assert block["is_error"] is True and "declined" in block["content"]


def test_approval_gate_allows_when_approved(settings: Settings) -> None:
    seen: list[str] = []

    def approve(name: str, _: dict[str, object]) -> bool:
        seen.append(name)
        return True

    api = FakeMessages(
        response("tool_use", tool_use("t1", "create_ticket", {"title": "Checkout 502s"})),
        response("end_turn", text("Created.")),
    )
    make_agent(api, settings, approver=approve).run("open a ticket")
    assert seen == ["create_ticket"]
    assert "is_error" not in api.calls[1]["messages"][-1]["content"][0]


def test_refusal_is_reported(settings: Settings) -> None:
    api = FakeMessages(
        response("refusal", stop_details=SimpleNamespace(category="cyber", explanation="no"))
    )
    result = make_agent(api, settings).run("bad")
    assert not result.completed
    assert result.refusal == {"category": "cyber", "explanation": "no"}


def test_max_tokens_is_not_completed(settings: Settings) -> None:
    api = FakeMessages(response("max_tokens", text("partial")))
    result = make_agent(api, settings).run("long")
    assert not result.completed and result.text == "partial"


def test_iteration_limit_raises() -> None:
    s = Settings(max_iterations=2)
    api = FakeMessages(response("pause_turn"), response("pause_turn"))
    with pytest.raises(AgentError, match="2 turns"):
        make_agent(api, s).run("loop")


def test_tool_timeout_becomes_error_result() -> None:
    def slow(_: object) -> str:
        time.sleep(1.5)
        return "late"

    reg = ToolRegistry([ToolSpec("slow", "slow tool", {"type": "object"}, slow)])
    s = Settings(
        tool_search=ToolSearchMode.OFF, programmatic_tool_calling=False, tool_timeout_s=0.2
    )
    api = FakeMessages(
        response("tool_use", tool_use("t1", "slow", {})), response("end_turn", text("ok"))
    )
    started = time.perf_counter()
    ToolAgent(reg, s, messages_api=api).run("go")
    assert time.perf_counter() - started < 1.2
    assert "timed out" in api.calls[1]["messages"][-1]["content"][0]["content"]


def test_usage_is_summed(settings: Settings) -> None:
    api = FakeMessages(response("pause_turn"), response("end_turn", text("x")))
    result = make_agent(api, settings).run("go")
    assert result.usage.input_tokens == 20 and result.usage.output_tokens == 10
