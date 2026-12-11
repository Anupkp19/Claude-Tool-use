"""Runtime configuration, read from environment variables.

Credentials are never read here: the Anthropic SDK resolves them itself
(``ANTHROPIC_API_KEY``, ``ANTHROPIC_AUTH_TOKEN`` or an ``ant auth login`` profile).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum


class ToolSearchMode(str, Enum):
    """How deferred tools are discovered at run time."""

    REGEX = "regex"  # Anthropic-hosted regex search (tool_search_tool_regex_20251119)
    BM25 = "bm25"  # Anthropic-hosted natural-language search (tool_search_tool_bm25_20251119)
    CUSTOM = "custom"  # Your own search, returning tool_reference blocks
    OFF = "off"  # Every tool is loaded up front


class ConfigError(ValueError):
    """Raised when an environment variable holds an invalid value."""


EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")
LOG_FORMATS = ("text", "json")
CATALOGS = ("demo", "large")


def _get_int(env: Mapping[str, str], key: str, default: int, minimum: int = 1) -> int:
    raw = env.get(key)
    if raw is None or raw == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{key} must be an integer, got {raw!r}") from exc
    if value < minimum:
        raise ConfigError(f"{key} must be >= {minimum}, got {value}")
    return value


def _get_float(env: Mapping[str, str], key: str, default: float) -> float:
    raw = env.get(key)
    if raw is None or raw == "":
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{key} must be a number, got {raw!r}") from exc
    if value <= 0:
        raise ConfigError(f"{key} must be > 0, got {value}")
    return value


def _get_bool(env: Mapping[str, str], key: str, default: bool) -> bool:
    raw = env.get(key)
    if raw is None or raw == "":
        return default
    lowered = raw.strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    raise ConfigError(f"{key} must be a boolean (true/false), got {raw!r}")


def _get_choice(env: Mapping[str, str], key: str, default: str, choices: tuple[str, ...]) -> str:
    value = (env.get(key) or default).strip().lower()
    if value not in choices:
        raise ConfigError(f"{key} must be one of {', '.join(choices)}, got {value!r}")
    return value


@dataclass(frozen=True)
class Settings:
    """All tunables for the agent. Build with :meth:`from_env`."""

    model: str = "claude-opus-5-5"
    max_tokens: int = 16000
    # Claude Opus 5.5 defaults to "medium"; we set it explicitly so behaviour is predictable.
    effort: str = "high"
    max_iterations: int = 25
    request_timeout_s: float = 600.0
    max_retries: int = 3
    tool_search: ToolSearchMode = ToolSearchMode.BM25
    programmatic_tool_calling: bool = True
    # Server-side refusal fallback ("default" lets the API pick by refusal category).
    refusal_fallback: bool = True
    tool_timeout_s: float = 30.0
    tool_workers: int = 8
    log_level: str = "INFO"
    log_format: str = "text"
    # Send each tool's input_examples (the article's third pattern).
    input_examples: bool = True
    # "demo": the 16 demo tools. "large": the demo tools plus ~350 generated ones.
    catalog: str = "demo"
    # Hard spend limits, enforced before every request (see budget.py).
    budget_usd: float = 3.0  # per run of the CLI
    spend_cap_usd: float = 8.0  # across all runs, tracked in the ledger file
    ledger_path: str = ".atu/spend.json"

    def __post_init__(self) -> None:
        if self.budget_usd > self.spend_cap_usd:
            raise ConfigError(
                f"ATU_BUDGET_USD ({self.budget_usd}) cannot be above "
                f"ATU_SPEND_CAP_USD ({self.spend_cap_usd})"
            )

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        e = os.environ if env is None else env
        try:
            tool_search = ToolSearchMode(
                (e.get("ATU_TOOL_SEARCH") or cls.tool_search.value).strip().lower()
            )
        except ValueError as exc:
            choices = ", ".join(m.value for m in ToolSearchMode)
            raise ConfigError(f"ATU_TOOL_SEARCH must be one of {choices}") from exc

        return cls(
            model=(e.get("ATU_MODEL") or cls.model).strip(),
            max_tokens=_get_int(e, "ATU_MAX_TOKENS", cls.max_tokens),
            effort=_get_choice(e, "ATU_EFFORT", cls.effort, EFFORT_LEVELS),
            max_iterations=_get_int(e, "ATU_MAX_ITERATIONS", cls.max_iterations),
            request_timeout_s=_get_float(e, "ATU_REQUEST_TIMEOUT_S", cls.request_timeout_s),
            max_retries=_get_int(e, "ATU_MAX_RETRIES", cls.max_retries, minimum=0),
            tool_search=tool_search,
            programmatic_tool_calling=_get_bool(e, "ATU_PROGRAMMATIC_TOOL_CALLING", True),
            refusal_fallback=_get_bool(e, "ATU_REFUSAL_FALLBACK", True),
            tool_timeout_s=_get_float(e, "ATU_TOOL_TIMEOUT_S", cls.tool_timeout_s),
            tool_workers=_get_int(e, "ATU_TOOL_WORKERS", cls.tool_workers),
            log_level=(e.get("ATU_LOG_LEVEL") or cls.log_level).strip().upper(),
            log_format=_get_choice(e, "ATU_LOG_FORMAT", cls.log_format, LOG_FORMATS),
            input_examples=_get_bool(e, "ATU_INPUT_EXAMPLES", True),
            catalog=_get_choice(e, "ATU_CATALOG", cls.catalog, CATALOGS),
            budget_usd=_get_float(e, "ATU_BUDGET_USD", cls.budget_usd),
            spend_cap_usd=_get_float(e, "ATU_SPEND_CAP_USD", cls.spend_cap_usd),
            ledger_path=(e.get("ATU_LEDGER_PATH") or cls.ledger_path).strip(),
        )
