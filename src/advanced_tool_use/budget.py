"""Spend limits that are enforced in code, not just documented.

Two limits apply to every request the agent sends:

* a **run budget** (``ATU_BUDGET_USD``) for one run of the CLI or one benchmark, and
* a **spend cap** (``ATU_SPEND_CAP_USD``) across all runs, kept in a small ledger file.

Before each request, :class:`BudgetGuard` works out the most that request could cost
(every input token at the full, uncached price, plus ``max_tokens`` of output) and raises
:class:`BudgetExceeded` if that could take either limit over. After each response it records
the actual cost from ``response.usage`` in the ledger right away, so a crash still counts.

Prices are per million tokens, Anthropic first-party API rates (cached 2026-11). Check
https://www.anthropic.com/pricing before relying on them; unknown models are refused.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Price:
    """USD per million tokens."""

    input: float
    output: float
    cache_read: float
    # 5-minute cache writes cost 1.25x the input price.
    cache_write_multiplier: float = 1.25
    # Shorter prompts are not cached even with a cache_control marker.
    min_cache_tokens: int = 512
    # Claude Haiku 5.5 charges more for prompts above 100K tokens.
    long_prompt_threshold: int | None = None
    long_input: float | None = None
    long_output: float | None = None

    @property
    def cache_write(self) -> float:
        return self.input * self.cache_write_multiplier

    def for_prompt(self, prompt_tokens: int) -> Price:
        """The price that applies to a request with this many prompt tokens."""
        if self.long_prompt_threshold is None or prompt_tokens <= self.long_prompt_threshold:
            return self
        assert self.long_input is not None and self.long_output is not None
        ratio = self.long_input / self.input
        return Price(
            self.long_input,
            self.long_output,
            self.cache_read * ratio,
            min_cache_tokens=self.min_cache_tokens,
        )


PRICES: dict[str, Price] = {
    "claude-opus-5-5": Price(input=4.00, output=20.00, cache_read=0.20),
    # Models a refusal fallback can route to, so their spend is counted correctly.
    "claude-opus-5": Price(input=5.00, output=25.00, cache_read=0.50),
    "claude-opus-4-8": Price(input=5.00, output=25.00, cache_read=0.50, min_cache_tokens=1024),
    "claude-sonnet-5": Price(input=2.00, output=10.00, cache_read=0.20, min_cache_tokens=1024),
    "claude-sonnet-5-5": Price(input=2.00, output=10.00, cache_read=0.10),
    "claude-haiku-5-5": Price(
        input=0.10,
        output=0.50,
        cache_read=0.01,
        long_prompt_threshold=100_000,
        long_input=0.50,
        long_output=2.50,
    ),
}


class BudgetExceeded(RuntimeError):
    """A request was stopped before it was sent, because it could go over a spend limit."""


class UnknownModelPrice(ValueError):
    """No price is known for the model, so spend cannot be limited."""


def price_for(model: str) -> Price:
    try:
        return PRICES[model]
    except KeyError as exc:
        known = ", ".join(sorted(PRICES))
        raise UnknownModelPrice(
            f"no price for model {model!r}; the spend limit needs one. Known: {known}"
        ) from exc


@dataclass
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0

    @classmethod
    def of(cls, usage: Any) -> TokenUsage:
        return cls(
            int(getattr(usage, "input_tokens", 0) or 0),
            int(getattr(usage, "output_tokens", 0) or 0),
            int(getattr(usage, "cache_read_input_tokens", 0) or 0),
            int(getattr(usage, "cache_creation_input_tokens", 0) or 0),
        )

    @property
    def prompt_tokens(self) -> int:
        return self.input_tokens + self.cache_read_input_tokens + self.cache_creation_input_tokens


def cost_usd(model: str, usage: Any) -> float:
    """Actual cost of one response from its ``usage`` block."""
    u = usage if isinstance(usage, TokenUsage) else TokenUsage.of(usage)
    p = price_for(model).for_prompt(u.prompt_tokens)
    return (
        u.input_tokens * p.input
        + u.cache_creation_input_tokens * p.cache_write
        + u.cache_read_input_tokens * p.cache_read
        + u.output_tokens * p.output
    ) / 1_000_000


def worst_case_usd(model: str, input_tokens: int, max_tokens: int) -> float:
    """The most a request can cost: all input uncached (or written to cache), full output."""
    p = price_for(model).for_prompt(input_tokens)
    return (input_tokens * max(p.input, p.cache_write) + max_tokens * p.output) / 1_000_000


# --------------------------------------------------------------------- token estimates

CHARS_PER_TOKEN = 3.0
"""Deliberately low (real JSON and English run ~3.5-4), so estimates err on the high side."""


def _jsonable(obj: Any) -> Any:
    if hasattr(obj, "model_dump"):
        return obj.model_dump(exclude_none=True)
    if hasattr(obj, "__dict__"):
        return {k: v for k, v in vars(obj).items() if not k.startswith("_")}
    return str(obj)


def estimate_tokens(obj: Any) -> int:
    """Rough, high-side token count of anything JSON-like (no API call)."""
    text = obj if isinstance(obj, str) else json.dumps(obj, default=_jsonable)
    return int(len(text) / CHARS_PER_TOKEN) + 1


_TOOL_REFERENCE = re.compile(r'"tool_name":\s*"([A-Za-z0-9_-]{1,64})"')


def estimate_request_tokens(request: Mapping[str, Any]) -> int:
    """High-side input tokens for a Messages request.

    Deferred tools cost nothing until tool search loads them; once a ``tool_reference`` to
    one appears in the history, its full definition is part of every later request.
    """
    tools = request.get("tools", [])
    messages_json = json.dumps(request.get("messages", []), default=_jsonable)
    loaded = set(_TOOL_REFERENCE.findall(messages_json))
    sent = [t for t in tools if not t.get("defer_loading") or t.get("name") in loaded]
    return (
        estimate_tokens(request.get("system", ""))
        + estimate_tokens(sent)
        + estimate_tokens(messages_json)
    )


# --------------------------------------------------------------------- ledger


class SpendLedger:
    """Spend across runs, in a JSON file. Not shared between machines."""

    def __init__(self, path: str | os.PathLike[str], cap_usd: float) -> None:
        self.path = Path(path)
        self.cap_usd = cap_usd
        self._lock = threading.Lock()

    def _read(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"total_usd": 0.0, "requests": 0, "entries": []}
        data: dict[str, Any] = json.loads(self.path.read_text())
        return data

    @property
    def total_usd(self) -> float:
        with self._lock:
            return float(self._read()["total_usd"])

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self.cap_usd - self.total_usd)

    def add(self, usd: float, model: str, label: str = "") -> float:
        with self._lock:
            data = self._read()
            data["total_usd"] = round(float(data["total_usd"]) + usd, 6)
            data["requests"] = int(data.get("requests", 0)) + 1
            entries: list[dict[str, Any]] = data.setdefault("entries", [])
            entries.append(
                {
                    "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "usd": round(usd, 6),
                    "model": model,
                    "label": label,
                }
            )
            del entries[:-500]  # keep the file small
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp.write_text(json.dumps(data, indent=2))
            os.replace(tmp, self.path)  # atomic: a crash never leaves half a file
            return float(data["total_usd"])


# --------------------------------------------------------------------- guard


class BudgetGuard:
    """Stops a run before any request that could go over the run budget or the spend cap."""

    def __init__(
        self,
        model: str,
        run_budget_usd: float,
        ledger: SpendLedger | None = None,
        *,
        safety_factor: float = 1.25,
        label: str = "",
    ) -> None:
        price_for(model)  # refuse unknown models up front
        if run_budget_usd <= 0:
            raise ValueError("run budget must be above zero")
        self.model = model
        self.run_budget_usd = run_budget_usd
        self.ledger = ledger
        self.safety_factor = safety_factor
        self.label = label
        self.spent_usd = 0.0
        self.requests = 0

    @property
    def remaining_usd(self) -> float:
        remaining = self.run_budget_usd - self.spent_usd
        if self.ledger is not None:
            remaining = min(remaining, self.ledger.remaining_usd)
        return max(0.0, remaining)

    def check(self, input_tokens: int, max_tokens: int) -> float:
        """Raise :class:`BudgetExceeded` unless the request's worst case fits. Returns it."""
        worst = worst_case_usd(self.model, int(input_tokens * self.safety_factor), max_tokens)
        remaining = self.remaining_usd
        if worst > remaining:
            ledger_left = self.ledger.remaining_usd if self.ledger is not None else None
            which = (
                "spend cap (ATU_SPEND_CAP_USD)"
                if ledger_left is not None and ledger_left < self.run_budget_usd - self.spent_usd
                else "run budget (ATU_BUDGET_USD)"
            )
            raise BudgetExceeded(
                f"stopped before request {self.requests + 1}: it could cost up to "
                f"${worst:.4f} but only ${remaining:.4f} is left in the {which}. "
                f"Spent this run: ${self.spent_usd:.4f}."
            )
        return worst

    def record(self, usage: Any, served_by: str | None = None) -> float:
        """Add one response's actual cost. Returns that cost.

        ``served_by`` is ``response.model``: after a refusal fallback another model may have
        answered. An unknown model is charged at the highest known price, to stay safe.
        """
        model = served_by or self.model
        if model not in PRICES:
            model = max(PRICES, key=lambda m: PRICES[m].output)
            log.warning("no price for %r; counting it at %s prices", served_by, model)
        usd = cost_usd(model, usage)
        self.spent_usd += usd
        self.requests += 1
        if self.ledger is not None:
            total = self.ledger.add(usd, self.model, self.label)
            log.info("spent $%.4f (run $%.4f, all runs $%.4f)", usd, self.spent_usd, total)
        return usd
