from types import SimpleNamespace

import pytest

from advanced_tool_use.agent import ToolAgent
from advanced_tool_use.budget import (
    BudgetExceeded,
    BudgetGuard,
    SpendLedger,
    TokenUsage,
    UnknownModelPrice,
    cost_usd,
    estimate_request_tokens,
    estimate_tokens,
    worst_case_usd,
)
from advanced_tool_use.config import ConfigError, Settings
from advanced_tool_use.tools.catalog import build_registry
from conftest import FakeMessages, response, text, tool_use

M = 1_000_000


def test_cost_uses_each_token_kind() -> None:
    assert cost_usd("claude-opus-5-5", TokenUsage(input_tokens=M)) == pytest.approx(4.0)
    assert cost_usd("claude-opus-5-5", TokenUsage(output_tokens=M)) == pytest.approx(20.0)
    assert cost_usd("claude-opus-5-5", TokenUsage(cache_read_input_tokens=M)) == pytest.approx(0.2)
    assert cost_usd("claude-opus-5-5", TokenUsage(cache_creation_input_tokens=M)) == pytest.approx(
        5.0
    )
    assert cost_usd("claude-sonnet-5-5", TokenUsage(input_tokens=M)) == pytest.approx(2.0)


def test_haiku_long_prompts_cost_more() -> None:
    short = cost_usd("claude-haiku-5-5", TokenUsage(input_tokens=100_000, output_tokens=1000))
    long = cost_usd("claude-haiku-5-5", TokenUsage(input_tokens=100_001, output_tokens=1000))
    assert short == pytest.approx((100_000 * 0.10 + 1000 * 0.50) / M)
    assert long == pytest.approx((100_001 * 0.50 + 1000 * 2.50) / M)


def test_cost_reads_sdk_style_usage_objects() -> None:
    usage = SimpleNamespace(input_tokens=1000, output_tokens=100, cache_read_input_tokens=None)
    assert cost_usd("claude-opus-5-5", usage) == pytest.approx((1000 * 4 + 100 * 20) / M)


def test_worst_case_assumes_full_output_and_cache_write_price() -> None:
    assert worst_case_usd("claude-opus-5-5", 10_000, 8000) == pytest.approx(
        (10_000 * 5.0 + 8000 * 20) / M
    )


def test_unknown_model_is_refused() -> None:
    with pytest.raises(UnknownModelPrice):
        BudgetGuard("claude-unknown-9", 1.0)


def test_estimates_err_high() -> None:
    text_ = "word " * 400  # about 400 real tokens
    assert estimate_tokens(text_) > 500
    request = {
        "system": "x" * 300,
        "tools": [{"name": "a", "defer_loading": True, "description": "y" * 3000}],
        "messages": [],
    }
    assert estimate_request_tokens(request) < 200  # deferred tools are not counted


def test_guard_stops_before_a_request_that_could_pass_the_budget() -> None:
    guard = BudgetGuard("claude-opus-5-5", 0.10)
    guard.check(1000, 1000)  # fits
    with pytest.raises(BudgetExceeded, match="run budget"):
        guard.check(50_000, 8000)  # up to ~$0.47
    assert guard.spent_usd == 0


def test_guard_records_spend_and_shrinks_what_is_left() -> None:
    guard = BudgetGuard("claude-opus-5-5", 1.0)
    guard.record(TokenUsage(input_tokens=100_000, output_tokens=10_000))  # $0.60
    assert guard.spent_usd == pytest.approx(0.6)
    assert guard.remaining_usd == pytest.approx(0.4)
    with pytest.raises(BudgetExceeded):
        guard.check(20_000, 16_000)  # up to ~$0.445


def test_unknown_fallback_model_is_charged_at_the_highest_price() -> None:
    guard = BudgetGuard("claude-sonnet-5-5", 5.0)
    usd = guard.record(TokenUsage(output_tokens=M), served_by="claude-something-new")
    assert usd == pytest.approx(25.0)


def test_ledger_persists_across_runs_and_caps_them(tmp_path: object) -> None:
    path = f"{tmp_path}/ledger/spend.json"
    first = BudgetGuard("claude-opus-5-5", 1.0, SpendLedger(path, cap_usd=1.5))
    first.record(TokenUsage(output_tokens=60_000))  # $1.20
    # A new run with a fresh run budget still sees what earlier runs spent.
    second = BudgetGuard("claude-opus-5-5", 1.0, SpendLedger(path, cap_usd=1.5))
    assert second.ledger is not None
    assert second.ledger.total_usd == pytest.approx(1.2)
    assert second.remaining_usd == pytest.approx(0.3)
    with pytest.raises(BudgetExceeded, match="spend cap"):
        second.check(10_000, 16_000)


def test_settings_reject_a_budget_above_the_cap() -> None:
    with pytest.raises(ConfigError):
        Settings(budget_usd=9, spend_cap_usd=8)
    with pytest.raises(ConfigError):
        Settings.from_env({"ATU_BUDGET_USD": "abc"})
    s = Settings.from_env({"ATU_BUDGET_USD": "1.5", "ATU_SPEND_CAP_USD": "4"})
    assert (s.budget_usd, s.spend_cap_usd) == (1.5, 4.0)


def test_agent_sends_nothing_when_the_budget_cannot_cover_the_request(
    settings: Settings,
) -> None:
    api = FakeMessages(response("end_turn", text("never")))
    guard = BudgetGuard("claude-opus-5-5", 0.01)  # less than max_tokens of output alone
    agent = ToolAgent(build_registry(settings), settings, messages_api=api, budget=guard)
    with pytest.raises(BudgetExceeded):
        agent.run("hi")
    assert api.calls == []


def test_agent_records_every_response(settings: Settings) -> None:
    api = FakeMessages(
        response("tool_use", tool_use("t1", "get_budget_by_level", {"level": "L4"})),
        response("end_turn", text("done")),
    )
    guard = BudgetGuard("claude-opus-5-5", 1.0)
    agent = ToolAgent(build_registry(settings), settings, messages_api=api, budget=guard)
    agent.run("budget for L4?")
    assert guard.requests == 2
    assert guard.spent_usd == pytest.approx(2 * (10 * 4 + 5 * 20) / M)
    assert api.calls[0]["cache_control"] == {"type": "ephemeral"}


def test_estimate_counts_deferred_tools_once_tool_search_loads_them() -> None:
    from advanced_tool_use.budget import estimate_request_tokens

    big = {"name": "zendesk_search_tickets", "defer_loading": True, "description": "x" * 3000}
    request = {"tools": [big], "messages": [{"role": "user", "content": "hi"}]}
    before = estimate_request_tokens(request)
    loaded = {
        **request,
        "messages": [
            *request["messages"],
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_search_tool_result",
                        "content": {
                            "type": "tool_search_tool_search_result",
                            "tool_references": [
                                {"type": "tool_reference", "tool_name": "zendesk_search_tickets"}
                            ],
                        },
                    }
                ],
            },
        ],
    }
    assert estimate_request_tokens(loaded) > before + 900
