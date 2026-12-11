import json
from pathlib import Path

import pytest

from advanced_tool_use import bench
from advanced_tool_use.agent import ToolCallRecord
from advanced_tool_use.budget import BudgetGuard
from advanced_tool_use.cli import main
from advanced_tool_use.config import Settings
from advanced_tool_use.tools.catalog import build_registry
from conftest import FakeMessages, response, text, tool_use

BASE = Settings(effort="medium", max_tokens=8000, refusal_fallback=False)


def test_plans_only_use_valid_calls() -> None:
    reg = build_registry(Settings(catalog="large"))
    for scenario in bench.SCENARIOS.values():
        called = {c.name for turn in scenario.plan for c in turn}
        assert scenario.expected_tools <= called
        for turn in scenario.plan:
            for call in turn:
                assert not reg.execute(call.name, call.input).is_error, call


@pytest.mark.parametrize("name", sorted(bench.SCENARIOS))
def test_advanced_is_estimated_cheaper(name: str) -> None:
    scenario = bench.SCENARIOS[name]
    base = bench.estimate(scenario, "baseline", BASE)
    adv = bench.estimate(scenario, "advanced", BASE)
    assert base.tools_sent > 300 and adv.tools_sent < 10
    assert adv.input_tokens < base.input_tokens / 5
    assert 0 < adv.cost_usd < base.cost_usd


def test_full_estimate_fits_the_default_budget_on_every_model() -> None:
    for model in ("claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"):
        s = Settings(model=model, effort="medium", max_tokens=8000)
        total = sum(
            bench.estimate(sc, m, s).cost_usd
            for sc in bench.SCENARIOS.values()
            for m in bench.MODES
        )
        assert total < s.budget_usd < 10


def test_exact_counter_replaces_the_heuristic() -> None:
    est = bench.estimate(bench.SCENARIOS["search"], "advanced", BASE, static_counter=lambda r: 7)
    assert est.static_tokens == 7


def _search_script() -> list[object]:
    return [
        response(
            "tool_use",
            tool_use("a", "hr_get_pto_balance", {"employee_id": "emp_105"}),
            tool_use("b", "finance_convert_currency", {"amount": 1200, "from": "USD", "to": "INR"}),
        ),
        response("end_turn", text("emp_105 has 3 PTO days left, and 1,200 USD is 99,840 INR.")),
    ]


def test_run_compares_both_modes() -> None:
    api = FakeMessages(*_search_script(), *_search_script())
    guard = BudgetGuard(BASE.model, 1.0)
    results = bench.run([bench.SCENARIOS["search"]], bench.MODES, BASE, guard, messages_api=api)
    assert [r.mode for r in results] == ["baseline", "advanced"]
    assert all(r.completed and r.correct and r.requests == 2 for r in results)
    assert sum(r.cost_usd for r in results) == pytest.approx(guard.spent_usd)
    baseline_tools = api.calls[0]["tools"]
    advanced_tools = api.calls[2]["tools"]
    assert not any(t.get("defer_loading") for t in baseline_tools)
    assert any(t.get("type", "").startswith("tool_search") for t in advanced_tools)
    assert "Advanced costs" in bench.format_results(results)


def test_run_stops_at_the_budget_and_skips_the_rest() -> None:
    api = FakeMessages()
    guard = BudgetGuard(BASE.model, 0.05)
    results = bench.run(list(bench.SCENARIOS.values()), bench.MODES, BASE, guard, messages_api=api)
    assert api.calls == []  # nothing was sent
    assert results[0].stopped_by_budget and "could cost" in (results[0].error or "")
    assert all(r.stopped_by_budget for r in results)
    assert guard.spent_usd == 0


def test_cli_bench_dry_run_spends_nothing(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["bench"]) == 0
    out = capsys.readouterr().out
    assert "Dry run" in out and "Advanced costs" in out


def test_cli_refuses_to_start_when_the_estimate_is_above_the_budget(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["bench", "--run", "--budget", "0.05"]) == 5
    assert "Not starting" in capsys.readouterr().err


def test_cli_refuses_a_budget_above_the_cap(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["bench", "--budget", "50"]) == 2


def test_cli_spend_reads_the_ledger(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "l.json"
    path.write_text(json.dumps({"total_usd": 1.25, "requests": 3, "entries": []}))
    monkeypatch.setenv("ATU_LEDGER_PATH", str(path))
    assert main(["spend"]) == 0
    assert "$1.2500 of $8.00" in capsys.readouterr().out


def _rec(name: str, inp: dict[str, object] | None = None, err: bool = False) -> ToolCallRecord:
    return ToolCallRecord(name, "id", "direct", err, 1.0, dict(inp or {}))


def test_search_grader_checks_both_numbers() -> None:
    g = bench.SCENARIOS["search"].grade
    assert g("3 days and 99,840 INR", []).correct
    assert g("3 days and 99840.00 INR", []).correct
    assert not g("13 days and 99,840 INR", []).correct
    assert not g("3 days and about 100,000 INR", []).correct


def test_budget_grader_needs_every_name() -> None:
    names = bench.expected_over_budget()
    assert len(names) == 6
    g = bench.SCENARIOS["budget"].grade
    assert g("Over budget: " + ", ".join(names), []).correct
    miss = g("Over budget: " + ", ".join(names[1:]), [])
    assert not miss.correct and names[0] in miss.note


def test_ticket_grader_checks_nested_fields() -> None:
    sc = bench.SCENARIOS["ticket"]
    good = dict(sc.plan[0][0].input)
    assert sc.grade("", [_rec("create_ticket", good)]).correct
    bad = {**good, "escalation": {"level": 2, "sla_hours": 4}}
    res = sc.grade("", [_rec("create_ticket", bad)])
    assert not res.correct and "SLA" in res.note
    assert not sc.grade("", []).correct
    assert not sc.grade("", [_rec("create_ticket", good, err=True)]).correct


@pytest.mark.parametrize("name", ["support", "incident"])
def test_read_only_graders_fail_on_writes(name: str) -> None:
    sc = bench.SCENARIOS[name]
    reads = [_rec(c.name, c.input) for c in sc.plan[0]]
    assert sc.grade("", reads).correct
    assert not sc.grade("", reads[:1]).correct
    write = _rec(reads[0].name.replace("_list_", "_update_").replace("_search_", "_update_"))
    assert "changed data" in sc.grade("", [*reads, write]).note


def test_caching_makes_multi_turn_runs_cheaper() -> None:
    for sc in bench.SCENARIOS.values():
        for m in bench.MODES:
            est = bench.estimate(sc, m, BASE)
            assert est.cost_usd < est.no_cache_usd


def test_prompts_below_the_cache_minimum_are_priced_uncached() -> None:
    def saved(e: bench.Estimate) -> float:
        return 1 - e.cost_usd / e.no_cache_usd

    sc = bench.SCENARIOS["search"]
    tiny = bench.estimate(sc, "advanced", BASE, static_counter=lambda r: 10)
    normal = bench.estimate(sc, "advanced", BASE)
    assert saved(tiny) < 0.01 < saved(normal)


def test_summary_table_puts_modes_side_by_side() -> None:
    ests = [bench.estimate(sc, m, BASE) for sc in bench.SCENARIOS.values() for m in bench.MODES]
    out = bench.format_estimates(ests, BASE.model)
    lines = [ln for ln in out.splitlines() if ln.split()[:1] and ln.split()[0] in bench.SCENARIOS]
    assert len(lines) == len(bench.SCENARIOS)
    assert all("%" in ln and "364 / " in ln for ln in lines)
    assert "Without prompt caching" in out and "Full run estimate" in out


def test_results_show_wrong_answers() -> None:
    script = [*_search_script()[:1], response("end_turn", text("No idea."))]
    api = FakeMessages(*script)
    guard = BudgetGuard(BASE.model, 1.0)
    (res,) = bench.run([bench.SCENARIOS["search"]], ["baseline"], BASE, guard, messages_api=api)
    assert res.completed and not res.correct and res.verdict == "no"
    assert "missing" in bench.format_results([res])
