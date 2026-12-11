"""The agent loop.

A manual loop (rather than the SDK's beta tool runner) because production needs things the
runner does not give you in one place: an approval gate before side effects, the code
execution ``container`` carried across programmatic tool calls, per-call timeouts, and
structured logs and token accounting for every turn.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from typing import Any, Protocol, cast

import anthropic

from .budget import BudgetGuard, estimate_request_tokens
from .config import Settings, ToolSearchMode
from .registry import JSON, ToolOutcome, ToolRegistry

log = logging.getLogger(__name__)

REFUSAL_FALLBACK_BETA = "server-side-fallback-2026-07-01"

Approver = Callable[[str, JSON], bool]
"""Called before a tool marked ``requires_approval`` runs; return False to decline."""


def deny_all(name: str, tool_input: JSON) -> bool:
    return False


class MessagesAPI(Protocol):
    def create(self, **kwargs: Any) -> Any: ...


class AgentError(RuntimeError):
    """The loop could not finish (for example, it hit the iteration limit)."""


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0

    def add(self, usage: Any) -> None:
        for name in vars(self):
            setattr(self, name, getattr(self, name) + (getattr(usage, name, 0) or 0))


@dataclass
class ToolCallRecord:
    name: str
    tool_use_id: str
    caller: str  # "direct" or the code execution version that called it
    is_error: bool
    duration_ms: float
    input: JSON = field(default_factory=dict)


@dataclass
class AgentResult:
    text: str
    stop_reason: str | None
    completed: bool
    iterations: int
    usage: Usage
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    refusal: JSON | None = None
    messages: list[JSON] = field(default_factory=list, repr=False)


DEFAULT_SYSTEM_PROMPT = """\
You are an operations assistant with access to company tools.
Be accurate: base every number you report on tool results, and say when data is missing.
"""


def build_system_prompt(registry: ToolRegistry, settings: Settings, base: str) -> str:
    """Add the guidance the article recommends: what tool categories exist and how to reach them."""
    parts = [base.strip()]
    categories = ", ".join(sorted(c for c in registry.categories() if c != "meta"))
    if settings.tool_search is not ToolSearchMode.OFF:
        searcher = (
            "search_tools" if settings.tool_search is ToolSearchMode.CUSTOM else "tool search"
        )
        parts.append(
            f"Only a few tools are loaded at the start. More are available in these categories: "
            f"{categories}. When you need a capability you don't see, use {searcher} to find "
            f"and load the right tool before answering."
        )
    if settings.programmatic_tool_calling and any(s.programmatic for s in registry.specs):
        parts.append(
            "When a task needs many tool calls or large intermediate data (for example, "
            "checking every member of a team), write code in code execution that calls the "
            "tools, filters and aggregates the results, and prints only what you need."
        )
    return "\n\n".join(parts)


class ToolAgent:
    def __init__(
        self,
        registry: ToolRegistry,
        settings: Settings | None = None,
        *,
        client: anthropic.Anthropic | None = None,
        messages_api: MessagesAPI | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        approver: Approver = deny_all,
        budget: BudgetGuard | None = None,
    ) -> None:
        self.registry = registry
        self.settings = settings or Settings.from_env()
        if messages_api is None:
            client = client or anthropic.Anthropic(
                timeout=self.settings.request_timeout_s, max_retries=self.settings.max_retries
            )
            # The SDK resource satisfies MessagesAPI at run time; its overloads are too
            # specific for a structural Protocol, hence the cast.
            self._api: MessagesAPI = cast(MessagesAPI, client.beta.messages)
        else:
            self._api = messages_api
        self._approver = approver
        self.budget = budget
        self.system_prompt = build_system_prompt(registry, self.settings, system_prompt)
        self._tools = registry.api_tools(
            self.settings.tool_search,
            self.settings.programmatic_tool_calling,
            self.settings.input_examples,
        )

    # ------------------------------------------------------------------ request

    def _request(self, messages: list[JSON], container: str | None) -> Any:
        kwargs = self.build_request(messages, container)
        if self.budget is not None:
            # Raises BudgetExceeded before anything is sent if the worst case doesn't fit.
            self.budget.check(estimate_request_tokens(kwargs), self.settings.max_tokens)
        response = self._api.create(**kwargs)
        if self.budget is not None:
            served_by = getattr(response, "model", None)
            self.budget.record(response.usage, served_by if isinstance(served_by, str) else None)
        return response

    def build_request(self, messages: list[JSON], container: str | None = None) -> JSON:
        """The keyword arguments for one Messages request (also used for cost estimates)."""
        s = self.settings
        kwargs: dict[str, Any] = {
            "model": s.model,
            "max_tokens": s.max_tokens,
            # Cache breakpoint on the system prompt also caches the tools rendered before it.
            # Deferred tools are not in the prefix, so the cache stays valid as Claude loads them.
            "system": [
                {"type": "text", "text": self.system_prompt, "cache_control": {"type": "ephemeral"}}
            ],
            "messages": messages,
            # Automatic caching: also caches the growing conversation (tool results included),
            # so each turn re-reads earlier turns at the cache-read price.
            "cache_control": {"type": "ephemeral"},
            "tools": self._tools,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": s.effort},
        }
        if container:
            kwargs["container"] = container
        if s.refusal_fallback:
            kwargs["betas"] = [REFUSAL_FALLBACK_BETA]
            kwargs["fallbacks"] = "default"
        return kwargs

    # ------------------------------------------------------------------ tools

    def _run_one(self, block: Any) -> tuple[ToolOutcome, float]:
        started = time.perf_counter()
        name, tool_input = block.name, dict(block.input or {})
        spec = self.registry.get(name)
        if spec is not None and spec.requires_approval and not self._approver(name, tool_input):
            outcome = ToolOutcome(
                f"The user declined to run {name}. Do not retry it; say what you would have done.",
                is_error=True,
            )
        else:
            outcome = self.registry.execute(name, tool_input)
        return outcome, (time.perf_counter() - started) * 1000

    def _run_tools(self, blocks: Sequence[Any], records: list[ToolCallRecord]) -> list[JSON]:
        """Run all tool calls of one turn concurrently; return results in call order."""
        timeout = self.settings.tool_timeout_s
        results: list[JSON] = []
        pool = ThreadPoolExecutor(max_workers=self.settings.tool_workers)
        # shutdown(wait=False) so one hung tool cannot block the loop past its timeout.
        try:
            futures = [pool.submit(self._run_one, b) for b in blocks]
            for block, future in zip(blocks, futures, strict=True):
                try:
                    outcome, ms = future.result(timeout=timeout)
                except FutureTimeout:
                    outcome, ms = (
                        ToolOutcome(f"Error: {block.name} timed out", True),
                        timeout * 1000,
                    )
                caller = getattr(getattr(block, "caller", None), "type", None) or "direct"
                log.info(
                    "tool %s caller=%s error=%s %.0fms",
                    block.name,
                    caller,
                    outcome.is_error,
                    ms,
                    extra={"tool": block.name, "caller": caller, "is_error": outcome.is_error},
                )
                records.append(
                    ToolCallRecord(
                        block.name, block.id, caller, outcome.is_error, ms, dict(block.input or {})
                    )
                )
                results.append(outcome.to_block(block.id))
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        return results

    # ------------------------------------------------------------------ loop

    def run(self, prompt: str | list[JSON]) -> AgentResult:
        messages: list[JSON] = (
            [{"role": "user", "content": prompt}] if isinstance(prompt, str) else list(prompt)
        )
        usage, records = Usage(), list[ToolCallRecord]()
        container: str | None = None
        response: Any = None

        for iteration in range(1, self.settings.max_iterations + 1):
            response = self._request(messages, container)
            usage.add(response.usage)
            # Keep the latest container id: programmatic calls resume inside it.
            new_container = getattr(response, "container", None)
            if new_container is not None and getattr(new_container, "id", None):
                container = new_container.id
            stop = response.stop_reason
            log.info(
                "turn %d stop=%s in=%s out=%s cache_read=%s",
                iteration,
                stop,
                getattr(response.usage, "input_tokens", None),
                getattr(response.usage, "output_tokens", None),
                getattr(response.usage, "cache_read_input_tokens", None),
                extra={"iteration": iteration, "stop_reason": stop},
            )
            # Always echo the full content: thinking, server tool blocks, tool_search results
            # and fallback blocks must come back unchanged.
            messages.append({"role": "assistant", "content": response.content})

            if stop == "pause_turn":
                continue  # server-side loop hit its limit; resend and it resumes
            if stop == "tool_use":
                calls = [b for b in response.content if b.type == "tool_use"]
                if not calls:
                    raise AgentError("stop_reason was tool_use but no tool_use block came back")
                # One user message with ONLY tool_result blocks (required for programmatic calls,
                # and it keeps parallel tool use working).
                messages.append({"role": "user", "content": self._run_tools(calls, records)})
                continue

            refusal = None
            if stop == "refusal":
                details = getattr(response, "stop_details", None)
                refusal = {
                    "category": getattr(details, "category", None),
                    "explanation": getattr(details, "explanation", None),
                }
                log.warning("request declined: %s", refusal)
            elif stop == "max_tokens":
                log.warning("response cut off at max_tokens=%d", self.settings.max_tokens)
            return AgentResult(
                text=_text_of(response),
                stop_reason=stop,
                completed=stop in ("end_turn", "stop_sequence"),
                iterations=iteration,
                usage=usage,
                tool_calls=records,
                refusal=refusal,
                messages=messages,
            )

        raise AgentError(
            f"no final answer after {self.settings.max_iterations} turns "
            f"(last stop_reason={getattr(response, 'stop_reason', None)})"
        )


def _text_of(response: Any) -> str:
    return "\n".join(b.text for b in response.content if b.type == "text").strip()
