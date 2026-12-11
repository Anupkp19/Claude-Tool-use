"""A client-side tool search, for when you want your own ranking instead of the hosted one.

The article notes you can build a custom search (embeddings, BM25, anything). The contract
is simple: a normal client tool whose ``tool_result`` holds ``tool_reference`` blocks naming
deferred tools. The API then loads those definitions into Claude's context.

This implementation is a dependency-free BM25 over each tool's name, description and
parameter names/descriptions. Swap :class:`ToolIndex` for an embedding index in production
if your catalog needs semantic matching.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable
from typing import Any

from .registry import JSON, ToolSpec

SEARCH_TOOL_NAME = "search_tools"
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    # Split snake_case and camelCase so "createPullRequest" matches "pull request".
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    return _TOKEN_RE.findall(text.replace("_", " ").lower())


def _schema_text(schema: JSON) -> str:
    parts: list[str] = []
    for key, prop in (schema.get("properties") or {}).items():
        parts.append(key)
        if isinstance(prop, dict):
            parts.append(str(prop.get("description", "")))
            if prop.get("type") == "object":
                parts.append(_schema_text(prop))
    return " ".join(parts)


class ToolIndex:
    """BM25 index over tool specs."""

    def __init__(self, specs: Iterable[ToolSpec], k1: float = 1.5, b: float = 0.75) -> None:
        self._k1, self._b = k1, b
        self._docs: dict[str, Counter[str]] = {}
        for spec in specs:
            text = " ".join(
                [
                    spec.name,
                    spec.name,
                    spec.category,
                    spec.description,
                    _schema_text(spec.input_schema),
                ]
            )
            self._docs[spec.name] = Counter(_tokens(text))
        n = len(self._docs) or 1
        self._avg_len = sum(sum(c.values()) for c in self._docs.values()) / n
        df: Counter[str] = Counter()
        for counts in self._docs.values():
            df.update(counts.keys())
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, limit: int = 5) -> list[tuple[str, float]]:
        terms = _tokens(query)
        scored: list[tuple[str, float]] = []
        for name, counts in self._docs.items():
            length = sum(counts.values())
            score = 0.0
            for term in terms:
                tf = counts.get(term, 0)
                if not tf:
                    continue
                denom = tf + self._k1 * (1 - self._b + self._b * length / (self._avg_len or 1))
                score += self._idf.get(term, 0.0) * tf * (self._k1 + 1) / denom
            if score > 0:
                scored.append((name, score))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:limit]


def make_search_tool(deferred: Iterable[ToolSpec]) -> ToolSpec:
    """Build the ``search_tools`` client tool over the given deferred specs."""
    index = ToolIndex(deferred)

    def handler(tool_input: JSON) -> Any:
        hits = index.search(tool_input["query"], limit=int(tool_input.get("limit", 5)))
        if not hits:
            return "No matching tools. Try other words, or a broader category name."
        return [{"type": "tool_reference", "tool_name": name} for name, _ in hits]

    return ToolSpec(
        name=SEARCH_TOOL_NAME,
        description=(
            "Search the catalog of additional tools by keyword and load the best matches. "
            "Use it whenever you need a capability that none of your loaded tools provide. "
            "Describe the capability in plain words, for example 'create support ticket' "
            "or 'calendar free slot'."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1, "description": "What you need to do."},
                "limit": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        handler=handler,
        category="meta",
        input_examples=({"query": "create a support ticket"}, {"query": "pto balance", "limit": 3}),
    )
