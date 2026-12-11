"""Tool registry: one place that knows every tool, how it is exposed to Claude, and how it runs.

A :class:`ToolSpec` carries the three advanced tool use settings from Anthropic's article:

* ``defer_loading``   - the tool is discoverable through tool search instead of loaded up front.
* ``programmatic``    - Claude may call the tool from code it runs in code execution
                        (``allowed_callers``), so large intermediate results stay out of context.
* ``input_examples``  - sample inputs that teach formats and when optional fields apply.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

from .config import ToolSearchMode

log = logging.getLogger(__name__)

# Tool versions. Programmatic tool calling needs code_execution_20260120 or later.
CODE_EXECUTION_TOOL_TYPE = "code_execution_20260120"
TOOL_SEARCH_TOOL_TYPES: dict[ToolSearchMode, tuple[str, str]] = {
    ToolSearchMode.REGEX: ("tool_search_tool_regex_20251119", "tool_search_tool_regex"),
    ToolSearchMode.BM25: ("tool_search_tool_bm25_20251119", "tool_search_tool_bm25"),
}

_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")

JSON = dict[str, Any]
Handler = Callable[[JSON], Any]
ToolContent = str | list[JSON]


class ToolDefinitionError(ValueError):
    """A tool definition is invalid (bad name, schema or example)."""


class ToolInputError(ValueError):
    """Claude sent an input that does not match the tool's schema."""


@dataclass(frozen=True)
class ToolOutcome:
    """What goes back to Claude in a ``tool_result`` block."""

    content: ToolContent
    is_error: bool = False

    def to_block(self, tool_use_id: str) -> JSON:
        block: JSON = {"type": "tool_result", "tool_use_id": tool_use_id, "content": self.content}
        if self.is_error:
            block["is_error"] = True
        return block


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: JSON
    handler: Handler
    category: str = "general"
    defer_loading: bool = False
    programmatic: bool = False
    input_examples: tuple[JSON, ...] = ()
    # Side-effecting tools are gated behind the agent's approver callback.
    requires_approval: bool = False
    _validator: Draft202012Validator = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not _NAME_RE.match(self.name):
            raise ToolDefinitionError(
                f"tool name {self.name!r} must match {_NAME_RE.pattern} (no dots or spaces)"
            )
        if not self.description.strip():
            raise ToolDefinitionError(f"tool {self.name!r} needs a description")
        if self.input_schema.get("type") != "object":
            raise ToolDefinitionError(f"tool {self.name!r}: input_schema must be an object")
        try:
            Draft202012Validator.check_schema(self.input_schema)
        except SchemaError as exc:
            raise ToolDefinitionError(f"tool {self.name!r}: invalid schema: {exc.message}") from exc
        validator = Draft202012Validator(self.input_schema)
        # The API does not always reject an example that breaks the schema, so check here.
        for i, example in enumerate(self.input_examples):
            errors = sorted(validator.iter_errors(example), key=lambda e: list(e.path))
            if errors:
                raise ToolDefinitionError(
                    f"tool {self.name!r}: input_examples[{i}] is invalid: {errors[0].message}"
                )
        if self.programmatic and self.requires_approval:
            # Calls made from code run without a pause for a human, so keep them read-only.
            raise ToolDefinitionError(
                f"tool {self.name!r}: a tool that needs approval cannot be programmatic"
            )
        object.__setattr__(self, "_validator", validator)

    def validate_input(self, tool_input: JSON) -> None:
        errors = sorted(self._validator.iter_errors(tool_input), key=lambda e: list(e.path))
        if errors:
            path = "/".join(str(p) for p in errors[0].path) or "<root>"
            raise ToolInputError(f"invalid input at {path}: {errors[0].message}")

    def to_api(self, *, defer: bool, programmatic: bool, examples: bool = True) -> JSON:
        tool: JSON = {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }
        if examples and self.input_examples:
            tool["input_examples"] = list(self.input_examples)
        if defer:
            tool["defer_loading"] = True
        if programmatic:
            tool["allowed_callers"] = [CODE_EXECUTION_TOOL_TYPE]
        return tool


class ToolRegistry:
    """Holds tool specs and turns them into the ``tools`` array for a request."""

    def __init__(self, specs: Iterable[ToolSpec] = ()) -> None:
        self._specs: dict[str, ToolSpec] = {}
        for spec in specs:
            self.register(spec)

    def register(self, spec: ToolSpec) -> ToolSpec:
        if spec.name in self._specs:
            raise ToolDefinitionError(f"duplicate tool name {spec.name!r}")
        self._specs[spec.name] = spec
        return spec

    def tool(self, **kwargs: Any) -> Callable[[Handler], Handler]:
        """Decorator form: ``@registry.tool(name=..., description=..., input_schema=...)``."""

        def wrap(fn: Handler) -> Handler:
            self.register(ToolSpec(handler=fn, **kwargs))
            return fn

        return wrap

    def __contains__(self, name: object) -> bool:
        return name in self._specs

    def __len__(self) -> int:
        return len(self._specs)

    def get(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    @property
    def specs(self) -> list[ToolSpec]:
        return list(self._specs.values())

    def categories(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for spec in self._specs.values():
            out.setdefault(spec.category, []).append(spec.name)
        return out

    def api_tools(
        self,
        search: ToolSearchMode,
        programmatic_tool_calling: bool,
        input_examples: bool = True,
    ) -> list[JSON]:
        """Build the request's ``tools`` array.

        With search off, everything is loaded up front. Otherwise deferred tools are sent
        with ``defer_loading: true`` and a search tool is added (hosted or custom).
        """
        tools: list[JSON] = []
        deferring = search is not ToolSearchMode.OFF
        if deferring and search in TOOL_SEARCH_TOOL_TYPES:
            tool_type, tool_name = TOOL_SEARCH_TOOL_TYPES[search]
            tools.append({"type": tool_type, "name": tool_name})
        if programmatic_tool_calling and any(s.programmatic for s in self._specs.values()):
            tools.append({"type": CODE_EXECUTION_TOOL_TYPE, "name": "code_execution"})
        for spec in self._specs.values():
            tools.append(
                spec.to_api(
                    defer=deferring and spec.defer_loading,
                    programmatic=programmatic_tool_calling and spec.programmatic,
                    examples=input_examples,
                )
            )
        if deferring and not any(
            "defer_loading" not in t for t in tools if t.get("name") != "code_execution"
        ):
            raise ToolDefinitionError("at least one tool must be loaded up front")
        return tools

    def execute(self, name: str, tool_input: JSON) -> ToolOutcome:
        """Validate and run one tool. Never raises: failures become ``is_error`` results."""
        spec = self._specs.get(name)
        if spec is None:
            return ToolOutcome(f"Error: unknown tool {name!r}", is_error=True)
        try:
            spec.validate_input(tool_input)
            result = spec.handler(tool_input)
        except ToolInputError as exc:
            return ToolOutcome(f"Error: {exc}", is_error=True)
        except Exception as exc:  # a tool bug must not kill the agent loop
            log.exception("tool %s raised", name)
            return ToolOutcome(f"Error: {name} failed: {type(exc).__name__}: {exc}", is_error=True)
        return ToolOutcome(_to_content(result))


def _to_content(result: Any) -> ToolContent:
    """Serialize a handler's return value for a ``tool_result``.

    A list of content blocks (for example ``tool_reference`` blocks from a custom search)
    passes through unchanged; anything else becomes a string, JSON when possible.
    """
    if isinstance(result, str):
        return result
    if (
        isinstance(result, list)
        and result
        and all(isinstance(b, dict) and "type" in b for b in result)
        and all(b["type"] in {"text", "tool_reference"} for b in result)
    ):
        return result
    return json.dumps(result, default=str, separators=(",", ":"))
