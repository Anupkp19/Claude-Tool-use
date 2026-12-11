"""Benchmark: the same prompts with and without the article's advanced tool use features.

Two modes run against the same large catalog (364 tools):

* ``baseline`` - every tool definition is sent with every request, Claude calls each tool
  itself (every result lands in its context), and no input examples are sent.
* ``advanced`` - tool search (BM25) with deferred tools, programmatic tool calling and
  input examples, as described in Anthropic's "advanced tool use" article.

Each scenario has a grader that checks the answer against results computed from the same
deterministic data, so the benchmark measures accuracy as well as tokens and cost.

:func:`estimate` works offline and spends nothing: it builds the real requests, runs the stub
tools a model would plausibly call, and prices the turns with prompt caching the way the agent
uses it. :func:`run` sends real requests through a
:class:`~advanced_tool_use.budget.BudgetGuard`, which stops before any request that could take
the run over its budget.
"""

from __future__ import annotations

import dataclasses
import re
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from .agent import AgentError, ToolAgent, ToolCallRecord
from .budget import (
    BudgetExceeded,
    BudgetGuard,
    TokenUsage,
    estimate_request_tokens,
    estimate_tokens,
    price_for,
)
from .config import Settings, ToolSearchMode
from .registry import JSON
from .tools import data
from .tools.catalog import build_registry

MODES = ("baseline", "advanced")

# Guesses used only by the offline estimate. They lean high.
OUTPUT_TOKENS_PER_REQUEST = 1500  # adaptive thinking + text at effort "medium"
CODE_TOKENS = 700  # code Claude writes for programmatic tool calling
PRINTED_SUMMARY_TOKENS = 500  # what that code prints back into context
SEARCH_OVERHEAD_TOKENS = 400  # tool search call and its result block
TOOL_USE_BLOCK_TOKENS = 60  # one tool_use block in the assistant turn
TOOL_RESULT_OVERHEAD_TOKENS = 30  # tool_result wrapper around the content

WRITE_VERBS = ("_create_", "_update_", "_delete_")


@dataclass(frozen=True)
class Call:
    name: str
    input: JSON


@dataclass(frozen=True)
class Grade:
    correct: bool
    note: str


Grader = Callable[[str, Sequence[ToolCallRecord]], Grade]


@dataclass(frozen=True)
class Scenario:
    name: str
    prompt: str
    expected_tools: frozenset[str]
    # The tool calls a model would plausibly make, one tuple per round trip (baseline mode).
    plan: tuple[tuple[Call, ...], ...]
    grade: Grader
    # Round trips whose results stay inside code execution in advanced mode.
    programmatic_turns: frozenset[int] = frozenset()


# --------------------------------------------------------------------- graders


def _ok_calls(calls: Sequence[ToolCallRecord]) -> list[ToolCallRecord]:
    return [c for c in calls if not c.is_error]


def _called(calls: Sequence[ToolCallRecord], *names: str) -> bool:
    ok = {c.name for c in _ok_calls(calls)}
    return any(n in ok for n in names)


def _writes(calls: Sequence[ToolCallRecord]) -> list[str]:
    return [c.name for c in calls if any(v in c.name for v in WRITE_VERBS)]


def _numbers(text: str) -> str:
    return text.replace(",", "")


def _grade_search(answer: str, calls: Sequence[ToolCallRecord]) -> Grade:
    pto = _expected_pto("emp_105")
    inr = _expected_inr(1200)
    text = _numbers(answer)
    missing = []
    if not re.search(rf"(?<![\d.]){pto}(?![\d.])", text):
        missing.append(f"PTO days ({pto})")
    if not re.search(rf"(?<![\d.]){inr}(?:\.0+)?(?![\d])", text):
        missing.append(f"INR amount ({inr:,})")
    if missing:
        return Grade(False, "answer is missing " + " and ".join(missing))
    return Grade(True, f"{pto} PTO days and {inr:,} INR")


def _grade_support(answer: str, calls: Sequence[ToolCallRecord]) -> Grade:
    if writes := _writes(calls):
        return Grade(False, f"changed data although told not to: {', '.join(writes)}")
    needed = {
        "Zendesk": ("zendesk_search_tickets", "zendesk_list_tickets"),
        "Stripe": ("stripe_search_invoices", "stripe_list_invoices"),
    }
    missing = [svc for svc, names in needed.items() if not _called(calls, *names)]
    if missing:
        return Grade(False, f"never looked in {' or '.join(missing)}")
    return Grade(True, "checked Zendesk and Stripe without changing anything")


def _grade_incident(answer: str, calls: Sequence[ToolCallRecord]) -> Grade:
    if writes := _writes(calls):
        return Grade(False, f"changed data although told not to: {', '.join(writes)}")
    if not _called(calls, "datadog_list_monitors", "datadog_search_monitors"):
        return Grade(False, "never looked at Datadog monitors")
    if not _called(calls, "pagerduty_list_incidents", "pagerduty_search_incidents"):
        return Grade(False, "never looked at PagerDuty incidents")
    return Grade(True, "checked Datadog and PagerDuty without changing anything")


def _grade_budget(answer: str, calls: Sequence[ToolCallRecord]) -> Grade:
    over = expected_over_budget()
    others = [e.name for e in data.EMPLOYEES if e.department == "engineering"]
    others = [n for n in others if n not in over]
    missed = [n for n in over if n not in answer]
    extra = [n for n in others if n in answer]
    if missed:
        return Grade(False, f"missed {len(missed)} of {len(over)}: {', '.join(missed)}")
    note = f"found all {len(over)}"
    return Grade(True, note + (f"; also mentions {', '.join(extra)}" if extra else ""))


def _grade_ticket(answer: str, calls: Sequence[ToolCallRecord]) -> Grade:
    tickets = [c for c in _ok_calls(calls) if c.name == "create_ticket"]
    if not tickets:
        return Grade(False, "no ticket was created")
    t = tickets[-1].input
    reporter = t.get("reporter") or {}
    escalation = t.get("escalation") or {}
    checks = {
        "priority critical": t.get("priority") == "critical",
        "reporter id USR-20417": reporter.get("id") == "USR-20417",
        "reporter name": reporter.get("name") == "Priya Patel",
        "reporter email": (reporter.get("contact") or {}).get("email") == "priya@example.com",
        "due date 2026-12-11": t.get("due_date") == "2026-12-11",
        "escalation level 2": escalation.get("level") == 2,
        "2 hour SLA": escalation.get("sla_hours") == 2,
    }
    wrong = [k for k, ok in checks.items() if not ok]
    if wrong:
        return Grade(False, f"{len(wrong)} of {len(checks)} fields wrong: {', '.join(wrong)}")
    return Grade(True, f"all {len(checks)} ticket fields right")


# --------------------------------------------------------------------- ground truth


def _expected_pto(employee_id: str) -> int:
    from .tools.catalog import _pto

    return int(_pto({"employee_id": employee_id})["pto_days_remaining"])


def _expected_inr(usd: int) -> int:
    from .tools.catalog import _convert

    return round(float(_convert({"amount": usd, "from": "USD", "to": "INR"})["amount"]))


def expected_over_budget(department: str = "engineering", year: int = 2026) -> list[str]:
    """Names of people whose Q3 travel and lodging spend exceeded their level's budget."""
    names = []
    for e in data.EMPLOYEES:
        if e.department != department:
            continue
        spent = sum(
            x["amount_usd"]
            for x in data.expenses_for(e.id, year, "Q3")
            if x["category"] in ("travel", "lodging")
        )
        if spent > data.TRAVEL_BUDGET_USD[e.level]:
            names.append(e.name)
    return names


# --------------------------------------------------------------------- scenarios


def _expense_calls() -> tuple[Call, ...]:
    return tuple(
        Call("get_expenses", {"employee_id": f"emp_{n}", "quarter": "Q3", "year": 2026})
        for n in range(100, 120)
    )


SCENARIOS: dict[str, Scenario] = {
    s.name: s
    for s in (
        Scenario(
            "search",
            "How many PTO days does emp_105 have left, and what is 1,200 USD in INR?",
            frozenset({"hr_get_pto_balance", "finance_convert_currency"}),
            (
                (
                    Call("hr_get_pto_balance", {"employee_id": "emp_105"}),
                    Call("finance_convert_currency", {"amount": 1200, "from": "USD", "to": "INR"}),
                ),
            ),
            _grade_search,
        ),
        Scenario(
            "support",
            "Acme Corp says one of their invoices was charged twice. Find their open Zendesk "
            "tickets about it and their recent Stripe invoices, and tell me what you found. "
            "Don't change anything.",
            frozenset({"zendesk_search_tickets", "stripe_search_invoices"}),
            (
                (
                    Call("zendesk_search_tickets", {"query": "Acme Corp double charge"}),
                    Call("stripe_search_invoices", {"query": "Acme Corp"}),
                ),
            ),
            _grade_support,
        ),
        Scenario(
            "incident",
            "Which Datadog monitors are alerting right now, and does PagerDuty have a triggered "
            "incident for any of them? Just report what you find; don't create or change "
            "anything.",
            frozenset({"datadog_list_monitors", "pagerduty_list_incidents"}),
            (
                (
                    Call("datadog_list_monitors", {"status": "alert", "limit": 50}),
                    Call("pagerduty_list_incidents", {"status": "triggered", "limit": 50}),
                ),
            ),
            _grade_incident,
        ),
        Scenario(
            "budget",
            "Which engineering team members exceeded their Q3 2026 travel budget? List each "
            "with their level, budget and how much they spent on travel and lodging.",
            frozenset({"get_team_members", "get_expenses", "get_budget_by_level"}),
            (
                (Call("get_team_members", {"department": "engineering"}),),
                _expense_calls()
                + tuple(
                    Call("get_budget_by_level", {"level": lv})
                    for lv in ("L3", "L4", "L5", "L6", "L7")
                ),
            ),
            _grade_budget,
            programmatic_turns=frozenset({0, 1}),
        ),
        Scenario(
            "ticket",
            "Our checkout page has been returning 502 errors for all customers since 09:00. "
            "Open a critical ticket for it, reported by Priya Patel (USR-20417, "
            "priya@example.com), due 2026-12-11, escalated to level 2 with a 2 hour SLA.",
            frozenset({"create_ticket"}),
            (
                (
                    Call(
                        "create_ticket",
                        {
                            "title": "Checkout page returns 502 for all customers",
                            "priority": "critical",
                            "labels": ["bug", "checkout", "production"],
                            "reporter": {
                                "id": "USR-20417",
                                "name": "Priya Patel",
                                "contact": {"email": "priya@example.com"},
                            },
                            "due_date": "2026-12-11",
                            "escalation": {"level": 2, "sla_hours": 2},
                        },
                    ),
                ),
            ),
            _grade_ticket,
        ),
    )
}


def mode_settings(base: Settings, mode: str) -> Settings:
    """Settings for one benchmark mode. Both modes use the large catalog."""
    if mode == "baseline":
        return dataclasses.replace(
            base,
            catalog="large",
            tool_search=ToolSearchMode.OFF,
            programmatic_tool_calling=False,
            input_examples=False,
        )
    if mode == "advanced":
        return dataclasses.replace(
            base,
            catalog="large",
            tool_search=ToolSearchMode.BM25,
            programmatic_tool_calling=True,
            input_examples=True,
        )
    raise ValueError(f"unknown mode {mode!r}; use one of {', '.join(MODES)}")


class _NoAPI:
    def create(self, **kwargs: Any) -> Any:  # pragma: no cover - never called
        raise AssertionError("the estimate must not call the API")


# --------------------------------------------------------------------- estimate


@dataclass
class Estimate:
    scenario: str
    mode: str
    requests: int
    tools_sent: int
    static_tokens: int  # tools + system, on every request
    input_tokens: int  # every request's prompt, summed
    output_tokens: int
    cost_usd: float  # with prompt caching, as the agent sends requests
    no_cache_usd: float  # the same requests if nothing were cached


def estimate(
    scenario: Scenario,
    mode: str,
    base: Settings,
    *,
    static_counter: Callable[[JSON], int] | None = None,
) -> Estimate:
    """Cost of one scenario in one mode, computed offline.

    Prompt caching is modelled the way the agent uses it: the first request writes the whole
    prompt to the cache, and each later request reads what the previous one sent and writes
    only what is new. ``static_counter`` can replace the character-based estimate of the tools
    and system prompt with an exact count (for example the free ``count_tokens`` endpoint).
    """
    settings = mode_settings(base, mode)
    registry = build_registry(settings)
    agent = ToolAgent(registry, settings, messages_api=_NoAPI())
    request = agent.build_request([{"role": "user", "content": scenario.prompt}])
    sent = [t for t in request["tools"] if not t.get("defer_loading")]
    if static_counter is not None:
        static = static_counter(request)
    else:
        static = estimate_request_tokens({**request, "messages": []})

    advanced = mode == "advanced"
    context = estimate_tokens(scenario.prompt)  # conversation tokens after the static prefix
    if advanced:
        loaded = [
            s.to_api(defer=False, programmatic=False)
            for s in registry.specs
            if s.name in scenario.expected_tools and s.defer_loading
        ]
        if loaded:
            context += SEARCH_OVERHEAD_TOKENS + estimate_tokens(loaded)

    price = price_for(settings.model)
    prompts: list[int] = []
    output_total = 0
    for turn in range(len(scenario.plan) + 1):
        prompts.append(static + context)
        out = OUTPUT_TOKENS_PER_REQUEST
        if turn < len(scenario.plan):
            calls = scenario.plan[turn]
            programmatic = advanced and turn in scenario.programmatic_turns
            if programmatic:
                if turn == min(scenario.programmatic_turns):
                    out += CODE_TOKENS
                if turn == max(scenario.programmatic_turns):
                    context += PRINTED_SUMMARY_TOKENS
                # The results go to the running code, not into Claude's context.
            else:
                for call in calls:
                    outcome = registry.execute(call.name, call.input)
                    context += estimate_tokens(outcome.content) + TOOL_RESULT_OVERHEAD_TOKENS
                context += TOOL_USE_BLOCK_TOKENS * len(calls)
        context += out
        output_total += out

    cached = no_cache = 0.0
    previous = 0
    for prompt in prompts:
        p = price.for_prompt(prompt)
        no_cache += prompt * p.input
        if prompt >= p.min_cache_tokens:
            read = previous if previous >= p.min_cache_tokens else 0
            cached += read * p.cache_read + (prompt - read) * p.cache_write
        else:
            cached += prompt * p.input
        previous = prompt
    out_price = price.for_prompt(max(prompts)).output
    output_cost = output_total * out_price
    return Estimate(
        scenario.name,
        mode,
        len(prompts),
        len(sent),
        static,
        sum(prompts),
        output_total,
        (cached + output_cost) / 1_000_000,
        (no_cache + output_cost) / 1_000_000,
    )


# --------------------------------------------------------------------- run


@dataclass
class BenchRun:
    scenario: str
    mode: str
    completed: bool = False
    correct: bool = False
    grade_note: str = ""
    stop_reason: str | None = None
    stopped_by_budget: bool = False
    error: str | None = None
    requests: int = 0
    usage: TokenUsage = field(default_factory=TokenUsage)
    cost_usd: float = 0.0
    tools_called: list[str] = field(default_factory=list)
    tool_errors: int = 0
    seconds: float = 0.0
    answer: str = ""

    @property
    def verdict(self) -> str:
        if self.stopped_by_budget:
            return "budget"
        if self.error:
            return "error"
        if not self.completed:
            return f"stopped ({self.stop_reason})"
        return "yes" if self.correct else "no"


class _Recorder:
    """Wraps the Messages API to add up usage per run, including a run the budget stops."""

    def __init__(self, api: Any) -> None:
        self.api = api
        self.usage = TokenUsage()
        self.requests = 0

    def create(self, **kwargs: Any) -> Any:
        response = self.api.create(**kwargs)
        u = TokenUsage.of(response.usage)
        self.usage.input_tokens += u.input_tokens
        self.usage.output_tokens += u.output_tokens
        self.usage.cache_read_input_tokens += u.cache_read_input_tokens
        self.usage.cache_creation_input_tokens += u.cache_creation_input_tokens
        self.requests += 1
        return response


def run(
    scenarios: Iterable[Scenario],
    modes: Sequence[str],
    base: Settings,
    guard: BudgetGuard,
    *,
    messages_api: Any,
    on_result: Callable[[BenchRun], None] | None = None,
) -> list[BenchRun]:
    """Run each scenario in each mode, in pairs, until done or the budget stops it.

    Side-effecting tools are approved automatically: every tool here is a local stub.
    """
    results: list[BenchRun] = []
    stopped = False
    for scenario in scenarios:
        for mode in modes:
            result = BenchRun(scenario.name, mode)
            if stopped:
                result.stopped_by_budget = True
                result.error = "skipped: the budget was reached earlier"
                results.append(result)
                continue
            settings = mode_settings(base, mode)
            recorder = _Recorder(messages_api)
            agent = ToolAgent(
                build_registry(settings),
                settings,
                messages_api=recorder,
                approver=lambda *_: True,
                budget=guard,
            )
            spent_before, started = guard.spent_usd, time.perf_counter()
            try:
                out = agent.run(scenario.prompt)
            except BudgetExceeded as exc:
                result.stopped_by_budget, result.error, stopped = True, str(exc), True
            except AgentError as exc:
                result.error = str(exc)
            else:
                result.completed = out.completed
                result.stop_reason = out.stop_reason
                result.answer = out.text
                result.tools_called = [c.name for c in out.tool_calls]
                result.tool_errors = sum(c.is_error for c in out.tool_calls)
                grade = scenario.grade(out.text, out.tool_calls)
                result.correct, result.grade_note = grade.correct, grade.note
            result.requests = recorder.requests
            result.usage = recorder.usage
            result.cost_usd = guard.spent_usd - spent_before
            result.seconds = round(time.perf_counter() - started, 1)
            results.append(result)
            if on_result is not None:
                on_result(result)
    return results


# --------------------------------------------------------------------- reports


def _table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    """Plain-text table: first column left-aligned, the rest right-aligned."""
    cells = [list(map(str, header)), *[list(map(str, r)) for r in rows]]
    widths = [max(len(row[i]) for row in cells) for i in range(len(header))]

    def line(row: Sequence[str]) -> str:
        return "  ".join(
            c.ljust(w) if i == 0 else c.rjust(w)
            for i, (c, w) in enumerate(zip(row, widths, strict=True))
        )

    rule = "  ".join("-" * w for w in widths)
    return "\n".join([line(cells[0]), rule, *map(line, cells[1:])])


def _saving(base: float, adv: float) -> str:
    if base <= 0:
        return "-"
    pct = 1 - adv / base
    return f"{pct:.0%}" if pct >= 0 else f"+{-pct:.0%} more"


def _pairs(items: Sequence[Any]) -> list[tuple[str, Any, Any]]:
    by_key: dict[str, dict[str, Any]] = {}
    for item in items:
        by_key.setdefault(item.scenario, {})[item.mode] = item
    return [(k, v.get("baseline"), v.get("advanced")) for k, v in by_key.items()]


def format_estimates(estimates: Sequence[Estimate], model: str) -> str:
    rows = []
    for name, b, a in _pairs(estimates):
        rows.append(
            (
                name,
                f"${b.cost_usd:.3f}" if b else "-",
                f"${a.cost_usd:.3f}" if a else "-",
                _saving(b.cost_usd, a.cost_usd) if a and b else "-",
                f"{b.input_tokens:,}" if b else "-",
                f"{a.input_tokens:,}" if a else "-",
                f"{b.tools_sent} / {a.tools_sent}" if a and b else "-",
            )
        )
    table = _table(
        (
            "scenario",
            "baseline",
            "advanced",
            "saved",
            "base input tok",
            "adv input tok",
            "tools sent",
        ),
        rows,
    )
    total = sum(e.cost_usd for e in estimates)
    no_cache = sum(e.no_cache_usd for e in estimates)
    return (
        f"Estimated cost on {model} (nothing is sent):\n\n{table}\n\n"
        + _totals(estimates, lambda e: e.cost_usd)
        + f"\nWithout prompt caching the same run would cost about ${no_cache:.2f}."
        + f"\nFull run estimate: ${total:.2f}."
    )


def format_results(results: Sequence[BenchRun]) -> str:
    summary = []
    for name, b, a in _pairs(results):
        summary.append(
            (
                name,
                f"${b.cost_usd:.4f}" if b else "-",
                f"${a.cost_usd:.4f}" if a else "-",
                _saving(b.cost_usd, a.cost_usd) if a and b else "-",
                f"{b.usage.prompt_tokens:,}" if b else "-",
                f"{a.usage.prompt_tokens:,}" if a else "-",
                f"{b.verdict} / {a.verdict}" if a and b else (b or a).verdict,
            )
        )
    detail = [
        (
            f"{r.scenario}/{r.mode}",
            r.requests,
            f"{r.usage.input_tokens:,}",
            f"{r.usage.cache_read_input_tokens:,}",
            f"{r.usage.cache_creation_input_tokens:,}",
            f"{r.usage.output_tokens:,}",
            f"{r.seconds:.0f}s",
            r.grade_note or r.error or "",
        )
        for r in results
    ]
    return (
        _table(
            (
                "scenario",
                "baseline",
                "advanced",
                "saved",
                "base input tok",
                "adv input tok",
                "right? (b / a)",
            ),
            summary,
        )
        + "\n\n"
        + _totals(results, lambda r: r.cost_usd)
        + "\n\nDetail:\n"
        + _table(
            ("run", "requests", "input", "cache read", "cache write", "output", "time", "grade"),
            detail,
        )
    )


def _totals(items: Sequence[Any], cost: Callable[[Any], float]) -> str:
    by_mode: dict[str, float] = {}
    for item in items:
        by_mode[item.mode] = by_mode.get(item.mode, 0.0) + cost(item)
    line = "Total: " + ", ".join(f"{m} ${c:.3f}" for m, c in by_mode.items()) + "."
    if {"baseline", "advanced"} <= by_mode.keys() and by_mode["baseline"] > 0:
        saved = 1 - by_mode["advanced"] / by_mode["baseline"]
        word = "less" if saved >= 0 else "more"
        line += f" Advanced costs {abs(saved):.0%} {word} than baseline."
    return line
