# claude-advanced-tool-use

A production-style Python starter that implements the three patterns from Anthropic's
[Introducing advanced tool use on the Claude Developer Platform](https://www.anthropic.com/research/advanced-tool-use):

| Pattern | Problem it solves | Where it lives |
| --- | --- | --- |
| **Tool search** | Tool definitions bloat the context and hurt tool selection | `registry.py` (`defer_loading`), `search.py` (custom search) |
| **Programmatic tool calling** | Large intermediate results and many round trips | `registry.py` (`allowed_callers`), `agent.py` (container + caller handling) |
| **Tool use examples** | Schemas can't show formats or when optional fields apply | `registry.py` (`input_examples`, validated), `tools/catalog.py` |

It uses the official `anthropic` Python SDK and defaults to **Claude Opus 5.5** (`claude-opus-5-5`).

> The article was written during the beta (`advanced-tool-use-2025-11-20`, `code_execution_20250825`).
> Those features are now generally available, so this project sends **no beta header** for them and uses
> the current tool versions: `tool_search_tool_regex_20251119` / `tool_search_tool_bm25_20251119` and
> `code_execution_20260120`.

## Quick start

```bash
git clone <this repo> && cd claude-advanced-tool-use
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

ant auth login            # or: export ANTHROPIC_API_KEY=...
atu demo budget           # programmatic tool calling over ~2,000 expense rows
atu demo search           # tool search finds deferred HR and finance tools
atu demo ticket           # tool use examples + an approval prompt before a side effect
atu run "Which sales reps have the most PTO left?"
atu tools                 # print the exact `tools` array that is sent
```

Exit codes: `0` finished, `1` stopped early (refusal or `max_tokens`), `2` config or auth problem,
`3` API error after retries, `4` the agent hit its turn limit.

## How each pattern is implemented

### 1. Tool search

Every tool is registered as a `ToolSpec`. Long-tail tools set `defer_loading=True`; they are sent
in every request but are not loaded into Claude's context until a search returns them. The three
most-used tools stay loaded (the article recommends 3 to 5). Because deferred tools are left out of
the prompt prefix, the cached system prompt and tools stay valid as Claude discovers more.

`ATU_TOOL_SEARCH` picks the search:

- `bm25` (default): Anthropic-hosted natural-language search.
- `regex`: Anthropic-hosted regex search.
- `custom`: your own search. `search.py` ships a dependency-free BM25 index exposed as a normal
  client tool (`search_tools`) that returns `tool_reference` blocks. Swap in an embedding index for
  semantic matching.
- `off`: load every tool up front, for comparison.

The system prompt lists the tool categories that exist and tells Claude to search for them, as
the article advises.

### 2. Programmatic tool calling (PTC)

`get_team_members`, `get_expenses` and `get_budget_by_level` are marked `programmatic=True`, which
adds `allowed_callers: ["code_execution_20260120"]` and the code execution tool. For
`atu demo budget`, Claude writes code that fans out over 20 people, pulls about 2,000 expense rows,
filters and sums them, and prints only the people over budget, so the raw rows never enter its
context.

What the loop in `agent.py` does to make this work:

- Reads `tool_use.caller` to tell direct calls from calls made by code, and logs it.
- Keeps the latest `container` id and sends it on every later request (required to resume code
  that is waiting on a tool result; a later response without a container keeps the old id).
- Replies with a user message that holds **only** `tool_result` blocks.
- Echoes every assistant turn unchanged, including `server_tool_use`, thinking and search results.
- Handles `pause_turn` by resending.

Descriptions of programmatic tools document their return format field by field, because Claude
writes parsing code against it. Only read-only, idempotent tools are programmatic: the registry
refuses a tool that is both programmatic and `requires_approval`. Note that `strict: true` can't be
combined with PTC, so inputs are validated client-side with `jsonschema` instead.

### 3. Tool use examples

`create_ticket` carries three `input_examples` (full, partial, minimal) that teach the date format,
the `USR-12345` reporter id format, kebab-case labels, and that escalation and contact details only
belong on critical incidents. Each example is validated against the tool's schema when the tool is
registered, because the API does not always reject a bad example.

## Production features

- **Configuration** from environment variables (`config.py`, `.env.example`), validated at start-up.
  No secrets in code: the SDK resolves `ANTHROPIC_API_KEY` or an `ant auth login` profile.
- **Retries and timeouts** via the SDK (`ATU_MAX_RETRIES`, `ATU_REQUEST_TIMEOUT_S`); each tool call
  has its own timeout (`ATU_TOOL_TIMEOUT_S`) and runs in a thread pool, all calls of a turn in parallel.
- **Errors never crash the loop**: unknown tools, invalid inputs, exceptions and timeouts come back
  to Claude as `is_error` tool results. API errors surface as typed SDK exceptions.
- **Approval gate**: tools with `requires_approval=True` (ticket, pull request, Slack post) call an
  `approver` callback first. The library default declines; the CLI asks on the terminal (`--yes` /
  `--no-approve` override).
- **Refusal fallback**: server-side `fallbacks: "default"` (beta `server-side-fallback-2026-07-01`)
  retries a declined request on a fallback model. Turn off with `ATU_REFUSAL_FALLBACK=false`.
  `stop_reason == "refusal"` is still reported with its category.
- **Prompt caching** on the system prompt (which also covers the tools rendered before it).
- **Adaptive thinking** with an explicit `effort` (`ATU_EFFORT`, default `high`).
- **Observability**: per-turn token usage (including cache reads) and per-tool latency, as text
  or JSON log lines (`ATU_LOG_FORMAT=json`).
- **Quality gates**: `pytest`, `ruff`, strict `mypy`, and a GitHub Actions workflow. A wire-level
  test drives the real SDK against a mocked HTTP transport, so request fields and response parsing
  are checked without network access.
- **Container image**: `Dockerfile` runs as a non-root user with JSON logs.

## Project layout

```
src/advanced_tool_use/
  config.py          Settings from environment variables
  registry.py        ToolSpec / ToolRegistry: defer_loading, allowed_callers, input_examples
  search.py          Custom client-side tool search (BM25) returning tool_reference blocks
  agent.py           The agent loop: containers, parallel tools, approvals, pause_turn, refusals
  logging_setup.py   Text or JSON logging
  cli.py             `atu` command
  tools/
    catalog.py       Demo tool catalog (replace the handlers with your services)
    data.py          Deterministic demo data
tests/               Unit tests and an SDK wire test
```

## Using it in your own service

```python
from advanced_tool_use import Settings, ToolAgent, ToolRegistry, ToolSpec

registry = ToolRegistry()


@registry.tool(
    name="get_order",
    description='Fetch one order. Returns {"order_id": str, "status": str, "total_usd": float}.',
    input_schema={
        "type": "object",
        "properties": {"order_id": {"type": "string", "pattern": "^ORD-[0-9]{6}$"}},
        "required": ["order_id"],
        "additionalProperties": False,
    },
    input_examples=({"order_id": "ORD-004211"},),
    programmatic=True,  # Claude may call it from code
)
def get_order(args):
    return orders_service.get(args["order_id"])


registry.register(
    ToolSpec(
        name="refund_order",
        description="Refund an order in full.",
        input_schema={...},
        handler=refund,
        defer_loading=True,
        requires_approval=True,
    )
)

agent = ToolAgent(registry, Settings.from_env(), approver=my_approval_check)
result = agent.run("Refund every order from yesterday that shipped late")
print(result.text, result.usage)
```

Choosing which pattern to use, per the article:

- Tool definitions over about 10K tokens, or 10+ tools: defer them and use tool search.
- Three or more dependent calls, or results you only need in aggregate: make the tools programmatic.
- Nested inputs, many optional fields, or domain conventions: add 1 to 5 realistic `input_examples`.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
mypy
```

Tests need no API key and make no network calls.

## Notes

- `claude-opus-5-5` rejects forced `tool_choice` (`any` / `tool`) and disabling thinking; this
  project uses `auto` and adaptive thinking. If you set `ATU_MODEL` to an older model such as
  Claude Haiku 4.5, adjust `thinking` in `agent.py`.
- Programmatic tool calls that wait more than about 4 minutes for a result time out inside the
  container, so keep `ATU_TOOL_TIMEOUT_S` well below that.
