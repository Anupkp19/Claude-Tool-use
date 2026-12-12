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

## How to run it

You need **Python 3.10 or newer** and git. GitHub's checks test it on Python 3.10, 3.12
and 3.13. Commands are for macOS and Linux shells; Windows differences are noted inline.

### 1. Get the code and install it

```bash
git clone https://github.com/Anupkp19/Claude-Tool-use.git
cd Claude-Tool-use
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
atu --help                         # should list: run, demo, tools, spend, bench
```

### 2. Check that everything works (free, no API key needed)

```bash
pytest                             # 82 tests, no network calls
atu tools                          # prints the exact tools array sent to Claude
atu bench                          # cost estimate for the benchmark; nothing is sent
atu spend                          # what has been spent so far ($0.00 on a fresh clone)
```

### 3. Add your Claude API key

Create an API key in the Claude Console and set it in your shell:

```bash
export ANTHROPIC_API_KEY=sk-ant-...        # Windows PowerShell: $env:ANTHROPIC_API_KEY="sk-ant-..."
```

Or keep it in a `.env` file (git ignores it) and load it into your shell:

```bash
cp .env.example .env               # then put your key after ANTHROPIC_API_KEY=
set -a && source .env && set +a    # the tool does not read .env by itself
```

`ant auth login` also works instead of a key. Without either, any command that calls the API stops
with `Not signed in` and exit code 2, and spends nothing.

### 4. Run the demos (small real API calls)

```bash
atu demo search           # tool search finds deferred HR and finance tools
atu demo budget           # programmatic tool calling over ~2,000 expense rows
atu demo ticket           # tool use examples + an approval prompt before a side effect
atu run "Which sales reps have the most PTO left?"
```

`atu demo ticket` asks before creating the ticket; add `--yes` to approve without asking.
To try a cheaper model, run `export ATU_MODEL=claude-sonnet-5-5` first. Each command prints what
it spent, and none can spend more than `ATU_BUDGET_USD` ($4.00 by default).

### 5. Run the benchmark

```bash
atu bench                                          # free estimate first
atu bench --run --scenario search                  # one scenario, about $0.45
atu bench --run                                    # everything: about $2.88 on Opus 5.5
atu bench --run --model claude-sonnet-5-5          # about $1.44
atu spend                                          # check the running total
```

`--run` refuses to start if the estimate is above what is left of the budget, and stops before any
request that could go over it. Results print as a side-by-side table and are saved as JSON in
`bench-results/`.

Exit codes: `0` finished, `1` stopped early (refusal or `max_tokens`), `2` config or auth problem,
`3` API error after retries, `4` the agent hit its turn limit, `5` stopped by the spend limit.

Every command that calls the API is capped by a spend limit (see below). `atu spend` shows what
has been spent so far.

## Benchmark: with and without advanced tool use

`atu bench` runs the same prompts in two modes against a large catalog of **364 tools**
(the 16 demo tools plus 348 generated ones across 35 services such as Jira, Zendesk, Salesforce,
Stripe, Datadog, PagerDuty, Okta, Kubernetes and GitLab; `tools/large_catalog.py`):

| Mode | Tool definitions | Tool results | Input examples |
| --- | --- | --- | --- |
| `baseline` | all 364 sent on every request | every result goes into Claude's context | off |
| `advanced` | 5 loaded, the rest found by tool search (BM25) | programmatic tool calling keeps bulk results in code | on |

Five scenarios, each graded against answers computed from the same deterministic data:

| Scenario | What Claude has to do | Graded right when |
| --- | --- | --- |
| `search` | find two tools among 364 (PTO balance, currency conversion) | the answer has both exact numbers |
| `support` | look up Zendesk tickets and Stripe invoices, change nothing | both services were read and nothing was written |
| `incident` | cross-check Datadog alerts with PagerDuty incidents, change nothing | both services were read and nothing was written |
| `budget` | 20 people, ~2,000 expense rows, 5 budget levels | all 6 people over budget are named |
| `ticket` | a nested ticket with ids, dates and an SLA | all 7 fields in the created ticket are right |

Every generated tool is a local stub, so nothing outside the Claude API is called or changed.

```bash
atu bench                                   # dry run: estimate only, free, nothing is sent
atu bench --count-tokens                    # exact count of tool definitions (free endpoint, needs sign-in)
atu bench --run                             # send real requests, capped by ATU_BUDGET_USD
atu bench --run --model claude-sonnet-5-5   # cheaper model
atu bench --run --scenario budget --budget 1.00
```

It prints one row per scenario with both modes side by side (cost, % saved, input tokens and
whether each answer was right), then a detail table with input, cache-read, cache-write and output
tokens and the grader's note, and saves the full results as JSON in `bench-results/`:

```
scenario  baseline  advanced  saved  base input tok  adv input tok  tools sent
--------  --------  --------  -----  --------------  -------------  ----------
search      $0.371    $0.077    79%         118,155          4,937     364 / 5
budget      $0.929    $0.131    86%         281,650          9,424     364 / 5
```

High-side estimate for a full run (all 5 scenarios, both modes, effort `medium`):

| Model | Baseline | Advanced | Full run |
| --- | --- | --- | --- |
| `claude-opus-5-5` | $2.42 | $0.45 | **about $2.88** |
| `claude-sonnet-5-5` | $1.21 | $0.23 | about $1.44 |
| `claude-haiku-5-5` | $0.13 | $0.01 | about $0.14 |

The estimate prices prompt caching the way the agent uses it: the first request writes the
prompt to the cache at 1.25x the input price, and each later request reads the earlier part at
the cache-read price and writes only what is new. Prompts under the model's cache minimum are
priced uncached. Without caching the same Opus run would be about $3.83. Output is assumed
generous (1,500 tokens a request), so real runs usually cost less. Code execution (used by programmatic tool calling) is billed by container time,
separately from tokens; see Anthropic's pricing page.

### Spend limits (enforced in code)

- `ATU_BUDGET_USD` (default **$4.00**): the most one CLI run or one benchmark may spend.
- `ATU_SPEND_CAP_USD` (default **$8.00**): the most all runs together may spend, tracked in a
  local ledger file (`ATU_LEDGER_PATH`, default `.atu/spend.json`). A budget above the cap is refused.

Before **every** request, `BudgetGuard` (`budget.py`) works out the most that request could cost:
every input token at the full price (with a 25% margin) plus `max_tokens` of output. If that could
take the run or the ledger over its limit, the run stops **before** the request is sent. After each
response, the actual cost from `response.usage` is written to the ledger straight away.
`atu bench --run` also refuses to start when the estimate is above what is left.
Unknown models are refused, because their cost can't be limited.

The ledger only sees what this tool spends. Set a spend limit in the Claude Console too, so other
usage on the same account is covered.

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
- **Prompt caching** on the system prompt (which also covers the tools rendered before it), plus
  automatic caching of the growing conversation, so earlier turns are re-read at the cache price.
- **Spend limits** enforced before every request (`ATU_BUDGET_USD`, `ATU_SPEND_CAP_USD`).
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
  budget.py          Prices, cost from usage, spend ledger, BudgetGuard
  bench.py           Baseline vs advanced benchmark and the offline estimate
  registry.py        ToolSpec / ToolRegistry: defer_loading, allowed_callers, input_examples
  search.py          Custom client-side tool search (BM25) returning tool_reference blocks
  agent.py           The agent loop: containers, parallel tools, approvals, pause_turn, refusals
  logging_setup.py   Text or JSON logging
  cli.py             `atu` command
  tools/
    catalog.py       Demo tool catalog (replace the handlers with your services)
    large_catalog.py 348 generated tools across 35 services, for the benchmark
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
