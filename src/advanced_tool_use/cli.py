"""Command line entry point: ``atu run "..."``, ``atu demo budget`` and ``atu tools``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict

import anthropic

from .agent import AgentError, AgentResult, ToolAgent, deny_all
from .config import ConfigError, Settings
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
    args = parser.parse_args(argv)

    try:
        settings = Settings.from_env()
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    configure_logging(settings.log_level, settings.log_format)
    registry = build_registry(settings)

    if args.command == "tools":
        tools = registry.api_tools(settings.tool_search, settings.programmatic_tool_calling)
        print(json.dumps(tools, indent=2))
        return 0

    approver = (lambda *_: True) if args.yes else deny_all if args.no_approve else _prompt_approver
    agent = ToolAgent(registry, settings, approver=approver)
    prompt = args.prompt if args.command == "run" else DEMOS[args.name]
    try:
        result = agent.run(prompt)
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
    except AgentError as exc:
        print(f"agent error: {exc}", file=sys.stderr)
        return 4
    _print_result(result, args.json)
    return 0 if result.completed else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
