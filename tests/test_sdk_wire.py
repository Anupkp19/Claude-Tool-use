"""Run the agent through the real Anthropic SDK against a mocked HTTP transport.

This checks, without network or credentials, that the SDK accepts every request field we
send and parses the response blocks the loop depends on (programmatic ``caller``, container).
"""

from __future__ import annotations

import json
from typing import Any

import anthropic
import httpx2
import pytest
from anthropic import DefaultHttpxClient

from advanced_tool_use.agent import REFUSAL_FALLBACK_BETA, ToolAgent
from advanced_tool_use.config import Settings
from advanced_tool_use.tools.catalog import build_registry

USAGE = {"input_tokens": 50, "output_tokens": 20}


def _message(
    stop: str, content: list[dict[str, Any]], container: str | None = None
) -> dict[str, Any]:
    msg: dict[str, Any] = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": content,
        "stop_reason": stop,
        "stop_sequence": None,
        "usage": USAGE,
    }
    if container:
        msg["container"] = {"id": container, "expires_at": "2026-12-12T00:00:00Z"}
    return msg


def test_real_sdk_round_trip() -> None:
    replies = [
        _message(
            "tool_use",
            [
                {
                    "type": "server_tool_use",
                    "id": "srvtoolu_1",
                    "name": "code_execution",
                    "input": {"code": "print(1)"},
                },
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "get_budget_by_level",
                    "input": {"level": "L4"},
                    "caller": {"type": "code_execution_20260120", "tool_id": "srvtoolu_1"},
                },
            ],
            container="container_abc",
        ),
        _message("end_turn", [{"type": "text", "text": "L4 budget is 7500 USD."}]),
    ]
    seen: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append({"headers": dict(request.headers), "body": json.loads(request.content)})
        return httpx2.Response(200, json=replies[len(seen) - 1])

    client = anthropic.Anthropic(
        api_key="test-key",
        max_retries=0,
        http_client=DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    agent = ToolAgent(build_registry(), Settings(), client=client)
    result = agent.run("What is the L4 travel budget?")

    assert result.completed and result.text == "L4 budget is 7500 USD."
    assert result.tool_calls[0].caller == "code_execution_20260120"

    first, second = seen
    assert REFUSAL_FALLBACK_BETA in first["headers"]["anthropic-beta"]
    body = first["body"]
    assert body["fallbacks"] == "default"
    assert body["thinking"] == {"type": "adaptive"}
    tools = {t["name"]: t for t in body["tools"]}
    assert tools["get_expenses"]["allowed_callers"] == ["code_execution_20260120"]
    assert tools["create_ticket"]["defer_loading"] is True
    assert len(tools["create_ticket"]["input_examples"]) == 3

    assert second["body"]["container"] == "container_abc"
    assistant = second["body"]["messages"][1]
    assert assistant["content"][1]["caller"]["type"] == "code_execution_20260120"
    results = second["body"]["messages"][2]["content"]
    assert results == [
        {
            "type": "tool_result",
            "tool_use_id": "toolu_1",
            "content": json.dumps(
                {
                    "level": "L4",
                    "travel_budget_usd": 7500,
                    "covers_categories": ["travel", "lodging"],
                    "period": "quarter",
                },
                separators=(",", ":"),
            ),
        }
    ]


def test_real_sdk_bench_run_with_budget() -> None:
    """The benchmark through the real SDK: usage is parsed and priced, SDK content blocks
    in the history can be estimated, and the request is accepted with top-level caching."""
    from advanced_tool_use import bench
    from advanced_tool_use.budget import BudgetGuard

    replies = [
        _message(
            "tool_use",
            [
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "hr_get_pto_balance",
                    "input": {"employee_id": "emp_105"},
                },
                {
                    "type": "tool_use",
                    "id": "toolu_2",
                    "name": "finance_convert_currency",
                    "input": {"amount": 1200, "from": "USD", "to": "INR"},
                },
            ],
        ),
        _message(
            "end_turn",
            [{"type": "text", "text": "emp_105 has 3 days left; 1,200 USD is 99,840 INR."}],
        ),
    ] * 2
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return httpx2.Response(200, json=replies[len(bodies) - 1])

    client = anthropic.Anthropic(
        api_key="test",
        http_client=DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    base = Settings(effort="medium", max_tokens=8000, refusal_fallback=False)
    guard = BudgetGuard(base.model, 1.0)
    results = bench.run(
        [bench.SCENARIOS["search"]], bench.MODES, base, guard, messages_api=client.beta.messages
    )
    assert all(r.completed and r.correct for r in results), [r.grade_note for r in results]
    assert guard.requests == 4
    assert guard.spent_usd == pytest.approx(4 * (50 * 4 + 20 * 20) / 1e6)
    assert bodies[0]["cache_control"] == {"type": "ephemeral"}
    assert "fallbacks" not in bodies[0]
