"""Benchmark: the same prompts with and without the article's advanced tool use features.

Two modes run against the same large catalog (~360 tools):

* ``baseline`` - every tool definition is sent with every request, Claude calls each tool
  itself (every result lands in its context), and no input examples are sent.
* ``advanced`` - tool search (BM25) with deferred tools, programmatic tool calling and
  input examples, as described in Anthropic's "advanced tool use" article.

``estimate`` works offline and spends nothing: it builds the real requests, runs the stub
tools a model would plausibly call, and prices the result on the high side. ``run`` sends
real requests through a :class:`~advanced_tool_use.budget.BudgetGuard`, which stops before
any request that could take the run over its budget.
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from .agent import AgentError, ToolAgent
from .budget import (
    BudgetExceeded,
    BudgetGuard,
    TokenUsage,
    estimate_request_tokens,
    estimate_tokens,
    price_for,
)
from .config import Settings, ToolSearchMode
from .registry import JSON, ToolRegistry
from .tools.catalog import build_registry

MODES = ("baseline", "advanced")

# High-side guesses used only by the offline estimate.
OUTPUT_TOKENS_PER_REQUEST = 1500  # adaptive thinking + text at effort "medium"
CODE_TOKENS = 700  # code Claude writes for programmatic tool calling
PRINTED_SUMMARY_TOKENS = 500  # what that code prints back into context
SEARCH_OVERHEAD_TOKENS = 400  # tool search call and its result block
MIN_CACHEABLE_PREFIX = 4096


@dataclass(frozen=True)
class Call:
    name: str
    input: JSON


@dataclass(frozen=True)
class Scenario:
    name: str
    prompt: str
    expected_tools: frozenset[str]
    # The tool calls a model would plausibly make, one tuple per round trip (baseline mode).
    plan: tuple[tuple[Call, ...], ...]
    # Round trips whose results stay inside code execution in advanced mode.
    programmatic_turns: frozenset[int] = frozenset()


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
    static_tokens: int  # tools + system on every request
    input_tokens: int  # every request's input, summed
    output_tokens: int
    cost_usd: float


def estimate(
    scenario: Scenario,
    mode: str,
    base: Settings,
    *,
    static_counter: Callable[[JSON], int] | None = None,
) -> Estimate:
    """High-side cost of one scenario in one mode, computed offline.

    ``static_counter`` can replace the character-based estimate of the tools and system
    prompt with an exact count (for example the free ``count_tokens`` endpoint).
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
    prompt_tokens = estimate_tokens(scenario.prompt)

    advanced = mode == "advanced"
    context = prompt_tokens  # conversation tokens after the static prefix
    if advanced:
        loaded = [
            s.to_api(defer=False, programmatic=False)
            for s in registry.specs
            if s.name in scenario.expected_tools and s.defer_loading
        ]
        if loaded:
            context += SEARCH_OVERHEAD_TOKENS + estimate_tokens(loaded)

    requests = len(scenario.plan) + 1
    input_total = output_total = 0
    for turn in range(requests):
        input_total += static + context
        out = OUTPUT_TOKENS_PER_REQUEST
        if turn < len(scenario.plan):
            calls = scenario.plan[turn]
            programmatic = advanced and turn in scenario.programmatic_turns
            if programmatic:
                if turn == min(scenario.programmatic_turns):
                    out += CODE_TOKENS
                # Results go to the running code, not to Claude's context.
            else:
                for call in calls:
                    outcome = registry.execute(call.name, call.input)
                    context += estimate_tokens(outcome.content) + 30
                context += 60 * len(calls)  # the tool_use blocks themselves
            if programmatic and turn == max(scenario.programmatic_turns):
                context += PRINTED_SUMMARY_TOKENS
        context += out
        output_total += out

    price = price_for(settings.model)
    cached = static >= MIN_CACHEABLE_PREFIX
    if cached:  # first request writes the prefix, later ones read it
        static_cost = static * price.cache_write + static * (requests - 1) * price.cache_read
    else:
        static_cost = static * requests * price.input
    rest = input_total - static * requests  # conversation: priced uncached (high side)
    p = price.for_prompt(static + context)
    cost = (static_cost + rest * p.input + output_total * p.output) / 1_000_000
    return Estimate(
        scenario.name, mode, requests, len(sent), static, input_total, output_total, cost
    )


# --------------------------------------------------------------------- run


@dataclass
class BenchRun:
    scenario: str
    mode: str
    completed: bool = False
    stop_reason: str | None = None
    stopped_by_budget: bool = False
    error: str | None = None
    requests: int = 0
    usage: TokenUsage = field(default_factory=TokenUsage)
    cost_usd: float = 0.0
    tools_called: list[str] = field(default_factory=list)
    tool_errors: int = 0
    expected_tools_used: bool = False
    seconds: float = 0.0
    answer: str = ""


class _Recorder:
    """Wraps the Messages API to add up usage per run."""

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
                result.error = "skipped: budget reached earlier"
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
                ok = {c.name for c in out.tool_calls if not c.is_error}
                result.expected_tools_used = scenario.expected_tools <= ok
            result.requests = recorder.requests
            result.usage = recorder.usage
            result.cost_usd = guard.spent_usd - spent_before
            result.seconds = round(time.perf_counter() - started, 1)
            results.append(result)
            if on_result is not None:
                on_result(result)
    return results


# --------------------------------------------------------------------- reports


def _row(cells: Sequence[object], widths: Sequence[int]) -> str:
    return "  ".join(
        str(c).ljust(w) if i < 2 else str(c).rjust(w)
        for i, (c, w) in enumerate(zip(cells, widths, strict=True))
    )


def format_estimates(estimates: Sequence[Estimate], model: str) -> str:
    widths = (10, 9, 6, 9, 13, 11, 9)
    lines = [
        f"Estimated cost on {model} (high side, nothing sent):",
        _row(
            ("scenario", "mode", "tools", "requests", "input tokens", "output tok", "cost"), widths
        ),
    ]
    for e in estimates:
        lines.append(
            _row(
                (
                    e.scenario,
                    e.mode,
                    e.tools_sent,
                    e.requests,
                    f"{e.input_tokens:,}",
                    f"{e.output_tokens:,}",
                    f"${e.cost_usd:.3f}",
                ),
                widths,
            )
        )
    lines.append(_totals(estimates, lambda e: e.cost_usd, lambda e: e.input_tokens))
    return "\n".join(lines)


def format_results(results: Sequence[BenchRun]) -> str:
    widths = (10, 9, 9, 10, 11, 11, 9, 9, 8)
    lines = [
        _row(
            (
                "scenario",
                "mode",
                "requests",
                "input",
                "cache read",
                "cache write",
                "output",
                "cost",
                "right?",
            ),
            widths,
        )
    ]
    for r in results:
        verdict = (
            "budget"
            if r.stopped_by_budget
            else "error"
            if r.error
            else "yes"
            if r.completed and r.expected_tools_used
            else "no"
        )
        u = r.usage
        lines.append(
            _row(
                (
                    r.scenario,
                    r.mode,
                    r.requests,
                    f"{u.input_tokens:,}",
                    f"{u.cache_read_input_tokens:,}",
                    f"{u.cache_creation_input_tokens:,}",
                    f"{u.output_tokens:,}",
                    f"${r.cost_usd:.4f}",
                    verdict,
                ),
                widths,
            )
        )
    lines.append(
        _totals(
            results,
            lambda r: r.cost_usd,
            lambda r: r.usage.prompt_tokens,
        )
    )
    return "\n".join(lines)


def _totals(
    items: Sequence[Any], cost: Callable[[Any], float], tokens: Callable[[Any], int]
) -> str:
    by_mode: dict[str, tuple[float, int]] = {}
    for item in items:
        c, t = by_mode.get(item.mode, (0.0, 0))
        by_mode[item.mode] = (c + cost(item), t + tokens(item))
    total = sum(c for c, _ in by_mode.values())
    parts = [f"{m}: ${c:.3f}, {t:,} input tokens" for m, (c, t) in by_mode.items()]
    line = "Total: " + "; ".join(parts) + f". All: ${total:.3f}."
    if {"baseline", "advanced"} <= by_mode.keys() and by_mode["baseline"][0] > 0:
        saved = 1 - by_mode["advanced"][0] / by_mode["baseline"][0]
        word = "less" if saved >= 0 else "more"
        line += f" Advanced costs {abs(saved):.0%} {word} than baseline."
    return line


def registry_for(mode: str, base: Settings) -> ToolRegistry:
    return build_registry(mode_settings(base, mode))
