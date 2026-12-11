"""Command line: ``atu run``, ``atu demo``, ``atu bench``, ``atu tools`` and ``atu spend``."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import anthropic

from . import bench
from .agent import AgentError, AgentResult, ToolAgent, deny_all
from .budget import BudgetExceeded, BudgetGuard, SpendLedger, UnknownModelPrice
from .config import EFFORT_LEVELS, ConfigError, Settings
from .logging_setup import configure_logging
from .registry import JSON
from .tools.catalog import build_registry

DEMOS = {
    "budget": (
        "Which engineering team members exceeded their Q3 travel budget this year? "
        "List each with their level, budget and how much they spent on travel and lodging."
    ),
    "ticket": (
        "Our checkout page has been returning 502 errors for all customers since 09:00. "
        "Open a critical ticket for it, reported by Priya Patel (USR-20417, "
        "priya@example.com), due today, escalated to level 2 with a 2 hour SLA."
    ),
    "search": "How many PTO days does emp_105 have left, and what is 1,200 USD in INR?",
}


def _prompt_approver(name: str, tool_input: JSON) -> bool:
    print(
        f"\nClaude wants to run {name} with:\n{json.dumps(tool_input, indent=2)}", file=sys.stderr
    )
    try:
        return input("Allow? [y/N] ").strip().lower() in {"y", "yes"}
    except EOFError:
        return False


def _print_result(result: AgentResult, as_json: bool) -> None:
    if as_json:
        payload = asdict(result)
        payload.pop("messages", None)
        print(json.dumps(payload, indent=2, default=str))
        return
    print(result.text or "(no text in the final response)")
    u = result.usage
    print(
        f"\n[stop={result.stop_reason} turns={result.iterations} "
        f"tool_calls={len(result.tool_calls)} "
        f"in={u.input_tokens} out={u.output_tokens} cache_read={u.cache_read_input_tokens}]",
        file=sys.stderr,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="atu", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run", help="Send a prompt to the agent")
    run_p.add_argument("prompt")
    demo_p = sub.add_parser("demo", help="Run a built-in scenario")
    demo_p.add_argument("name", choices=sorted(DEMOS))
    for p in (run_p, demo_p):
        p.add_argument(
            "--yes", action="store_true", help="Approve side-effecting tools without asking"
        )
        p.add_argument("--no-approve", action="store_true", help="Decline all side-effecting tools")
        p.add_argument("--json", action="store_true", help="Print the result as JSON")
    sub.add_parser("tools", help="Show the tools array that would be sent")
    sub.add_parser("spend", help="Show what the ledger has recorded against ATU_SPEND_CAP_USD")
    bench_p = sub.add_parser(
        "bench",
        help="Compare token use and cost with and without advanced tool use",
        description=(
            "Without --run this only estimates (free, nothing is sent). With --run it sends "
            "real requests and stops before any request that could pass the budget."
        ),
    )
    bench_p.add_argument("--run", action="store_true", help="Send real requests (costs money)")
    bench_p.add_argument(
        "--scenario",
        action="append",
        choices=sorted(bench.SCENARIOS),
        help="Scenario to include (repeat for more; default: all)",
    )
    bench_p.add_argument("--mode", choices=(*bench.MODES, "both"), default="both")
    bench_p.add_argument("--model", help="Model to benchmark (default: ATU_MODEL)")
    bench_p.add_argument("--budget", type=float, help="Run budget in USD (default: ATU_BUDGET_USD)")
    bench_p.add_argument("--effort", choices=EFFORT_LEVELS, default="medium")
    bench_p.add_argument("--max-tokens", type=int, default=8000)
    bench_p.add_argument(
        "--count-tokens",
        action="store_true",
        help="Count the tools and system prompt exactly with the free count_tokens endpoint",
    )
    bench_p.add_argument("--out", default="bench-results", help="Folder for JSON results")
    args = parser.parse_args(argv)

    try:
        settings = Settings.from_env()
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    configure_logging(settings.log_level, settings.log_format)
    registry = build_registry(settings)

    if args.command == "tools":
        tools = registry.api_tools(
            settings.tool_search, settings.programmatic_tool_calling, settings.input_examples
        )
        print(json.dumps(tools, indent=2))
        return 0
    if args.command == "spend":
        ledger = SpendLedger(settings.ledger_path, settings.spend_cap_usd)
        print(
            f"Spent ${ledger.total_usd:.4f} of ${settings.spend_cap_usd:.2f} "
            f"(ledger: {settings.ledger_path}). ${ledger.remaining_usd:.4f} left."
        )
        return 0
    if args.command == "bench":
        return _bench(args, settings)

    approver = (lambda *_: True) if args.yes else deny_all if args.no_approve else _prompt_approver
    try:
        guard = _guard(settings, settings.budget_usd, label=args.command)
    except (UnknownModelPrice, ConfigError) as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    agent = ToolAgent(registry, settings, approver=approver, budget=guard)
    prompt = args.prompt if args.command == "run" else DEMOS[args.name]
    code = _call_api(lambda: agent.run(prompt))
    if isinstance(code, int):
        return code
    result: AgentResult = code
    print(f"[spent ${guard.spent_usd:.4f} this run]", file=sys.stderr)
    _print_result(result, args.json)
    return 0 if result.completed else 1


def _guard(settings: Settings, budget: float, label: str) -> BudgetGuard:
    if budget > settings.spend_cap_usd:
        raise ConfigError(
            f"budget ${budget:.2f} is above ATU_SPEND_CAP_USD (${settings.spend_cap_usd:.2f})"
        )
    ledger = SpendLedger(settings.ledger_path, settings.spend_cap_usd)
    return BudgetGuard(settings.model, budget, ledger, label=label)


def _call_api(fn: Any) -> Any:
    """Run ``fn`` and turn API failures into exit codes (an int) instead of tracebacks."""
    try:
        return fn()
    except anthropic.AuthenticationError:
        print(
            "Credentials were rejected: check ANTHROPIC_API_KEY or `ant auth login`.",
            file=sys.stderr,
        )
        return 2
    except TypeError as exc:
        # The SDK raises TypeError when it finds no credentials at all.
        if "authentication method" not in str(exc):
            raise
        print("Not signed in: run `ant auth login` or set ANTHROPIC_API_KEY.", file=sys.stderr)
        return 2
    except anthropic.RateLimitError as exc:
        print(f"Rate limited after retries: {exc.message}", file=sys.stderr)
        return 3
    except anthropic.APIStatusError as exc:
        print(f"API error {exc.status_code}: {exc.message}", file=sys.stderr)
        return 3
    except anthropic.APIConnectionError:
        print("Could not reach the Claude API (network error).", file=sys.stderr)
        return 3
    except BudgetExceeded as exc:
        print(f"budget: {exc}", file=sys.stderr)
        return 5
    except AgentError as exc:
        print(f"agent error: {exc}", file=sys.stderr)
        return 4


def _bench(args: argparse.Namespace, env_settings: Settings) -> int:
    base = dataclasses.replace(
        env_settings,
        model=args.model or env_settings.model,
        effort=args.effort,
        max_tokens=args.max_tokens,
        # A fallback would answer on another model and muddy the comparison.
        refusal_fallback=False,
    )
    budget = args.budget if args.budget is not None else base.budget_usd
    scenarios = [bench.SCENARIOS[n] for n in (args.scenario or bench.SCENARIOS)]
    modes = bench.MODES if args.mode == "both" else (args.mode,)
    try:
        guard = _guard(base, budget, label="bench")
    except (UnknownModelPrice, ConfigError) as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2

    counter = _token_counter(base) if args.count_tokens else None
    estimates = _call_api(
        lambda: [
            bench.estimate(s, m, base, static_counter=counter) for s in scenarios for m in modes
        ]
    )
    if isinstance(estimates, int):
        return estimates
    total = sum(e.cost_usd for e in estimates)
    print(bench.format_estimates(estimates, base.model))
    print(
        f"\nBudget: ${budget:.2f} for this run; ${guard.remaining_usd:.2f} usable "
        f"(spend cap ${base.spend_cap_usd:.2f}, ledger {base.ledger_path})."
    )
    if not args.run:
        print("Dry run: nothing was sent and nothing was spent. Add --run to send requests.")
        return 0
    if total > guard.remaining_usd:
        print(
            f"Not starting: the estimate (${total:.2f}) is above what is usable "
            f"(${guard.remaining_usd:.2f}). Pick fewer scenarios, a cheaper --model, "
            f"or raise --budget.",
            file=sys.stderr,
        )
        return 5

    print("\nRunning. Each request is checked against the budget before it is sent.\n")
    results = _call_api(
        lambda: bench.run(
            scenarios,
            modes,
            base,
            guard,
            messages_api=anthropic.Anthropic(
                timeout=base.request_timeout_s, max_retries=base.max_retries
            ).beta.messages,
            on_result=lambda r: print(
                f"  {r.scenario}/{r.mode}: ${r.cost_usd:.4f}"
                + (f" ({r.error})" if r.error else ""),
                file=sys.stderr,
            ),
        )
    )
    if isinstance(results, int):
        print(f"[spent ${guard.spent_usd:.4f} before stopping]", file=sys.stderr)
        return results
    print(bench.format_results(results))
    ledger_total = guard.ledger.total_usd if guard.ledger else guard.spent_usd
    print(f"\nSpent ${guard.spent_usd:.4f} this run; ${ledger_total:.4f} across all runs.")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"bench-{datetime.now():%Y%m%d-%H%M%S}.json"
    path.write_text(
        json.dumps(
            {
                "model": base.model,
                "effort": base.effort,
                "estimates": [asdict(e) for e in estimates],
                "results": [asdict(r) for r in results],
                "spent_usd": guard.spent_usd,
            },
            indent=2,
            default=str,
        )
    )
    print(f"Saved {path}")
    return 0 if all(r.completed and not r.error for r in results) else 1


def _token_counter(settings: Settings) -> Any:
    def count(request: dict[str, Any]) -> int:
        client = anthropic.Anthropic(timeout=60, max_retries=settings.max_retries)
        kwargs = {k: request[k] for k in ("model", "system", "tools", "thinking") if k in request}
        res = client.beta.messages.count_tokens(
            messages=[{"role": "user", "content": "."}], **kwargs
        )
        return int(res.input_tokens)

    return count


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
