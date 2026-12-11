"""Demo tool catalog showing all three advanced tool use patterns.

* Budget tools (``get_team_members``, ``get_expenses``, ``get_budget_by_level``) are loaded up
  front and **programmatic**: Claude fans out over 20 people and ~2,000 expense rows in code,
  and only the summary reaches its context. Their descriptions spell out the return format,
  because Claude writes parsing code against it.
* Everything else is **deferred** and found through tool search.
* ``create_ticket`` carries **input examples** that teach date/ID formats and when the
  optional nested fields belong.

Replace the handlers with calls to your real systems; keep the definitions' shape.
"""

from __future__ import annotations

import hashlib
import itertools
import threading
from datetime import date, datetime, timedelta

from ..config import Settings, ToolSearchMode
from ..registry import JSON, ToolRegistry, ToolSpec
from ..search import make_search_tool
from . import data
from .large_catalog import large_catalog_tools

_ticket_ids = itertools.count(1001)
_lock = threading.Lock()
TICKETS: list[JSON] = []  # in-memory sink for create_ticket; swap for your tracker


def _stable_int(*parts: str, mod: int) -> int:
    digest = hashlib.sha256(":".join(parts).encode()).hexdigest()
    return int(digest[:8], 16) % mod


# ---------------------------------------------------------------- programmatic tools


def get_team_members(args: JSON) -> list[JSON]:
    return [e.as_dict() for e in data.EMPLOYEES if e.department == args["department"]]


def get_expenses(args: JSON) -> list[JSON]:
    if args["employee_id"] not in data.EMPLOYEES_BY_ID:
        raise ValueError(f"no employee with id {args['employee_id']}")
    year = args.get("year", date.today().year)
    return data.expenses_for(args["employee_id"], year, args["quarter"])


def get_budget_by_level(args: JSON) -> JSON:
    return {
        "level": args["level"],
        "travel_budget_usd": data.TRAVEL_BUDGET_USD[args["level"]],
        "covers_categories": ["travel", "lodging"],
        "period": "quarter",
    }


PROGRAMMATIC_TOOLS = [
    ToolSpec(
        name="get_team_members",
        category="finance",
        description=(
            "List every employee in a department. Returns a JSON array of objects: "
            '{"id": str like "emp_123", "name": str, "department": str, "level": str '
            "one of L3..L7}. Safe to call repeatedly and in parallel."
        ),
        input_schema={
            "type": "object",
            "properties": {"department": {"type": "string", "enum": list(data.DEPARTMENTS)}},
            "required": ["department"],
            "additionalProperties": False,
        },
        handler=get_team_members,
        programmatic=True,
    ),
    ToolSpec(
        name="get_expenses",
        category="finance",
        description=(
            "All expense line items for one employee in one quarter (often 100+ rows). "
            'Returns a JSON array of objects: {"expense_id": str, "date": "YYYY-MM-DD", '
            '"category": one of travel|lodging|meals|software|conference, '
            '"amount_usd": float, "status": "approved"|"pending", "description": str}. '
            "Read-only; safe to call in parallel for many employees."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "employee_id": {"type": "string", "pattern": "^emp_[0-9]+$"},
                "quarter": {"type": "string", "enum": list(data.QUARTERS)},
                "year": {
                    "type": "integer",
                    "minimum": 2000,
                    "maximum": 2100,
                    "description": "Defaults to the current year.",
                },
            },
            "required": ["employee_id", "quarter"],
            "additionalProperties": False,
        },
        handler=get_expenses,
        programmatic=True,
    ),
    ToolSpec(
        name="get_budget_by_level",
        category="finance",
        description=(
            "Quarterly travel budget for an employee level. Returns a JSON object: "
            '{"level": str, "travel_budget_usd": int, "covers_categories": ["travel", '
            '"lodging"], "period": "quarter"}. Only expenses in covers_categories count '
            "against the budget."
        ),
        input_schema={
            "type": "object",
            "properties": {"level": {"type": "string", "enum": list(data.LEVELS)}},
            "required": ["level"],
            "additionalProperties": False,
        },
        handler=get_budget_by_level,
        programmatic=True,
    ),
]

# ---------------------------------------------------------------- tool with examples


def create_ticket(args: JSON) -> JSON:
    with _lock:
        ticket = {"ticket_id": f"TCK-{next(_ticket_ids)}", "status": "open", **args}
        TICKETS.append(ticket)
    return {"ticket_id": ticket["ticket_id"], "status": "open"}


CREATE_TICKET = ToolSpec(
    name="create_ticket",
    category="support",
    description=(
        "Create a support or engineering ticket. Use priority and escalation only for "
        'customer-facing incidents. Returns {"ticket_id": str, "status": "open"}.'
    ),
    input_schema={
        "type": "object",
        "properties": {
            "title": {"type": "string", "minLength": 3},
            "priority": {"type": "string", "enum": ["low", "medium", "high", "critical"]},
            "labels": {
                "type": "array",
                "items": {"type": "string", "pattern": "^[a-z][a-z0-9-]*$"},
            },
            "reporter": {
                "type": "object",
                "properties": {
                    "id": {"type": "string", "pattern": "^USR-[0-9]{5}$"},
                    "name": {"type": "string"},
                    "contact": {
                        "type": "object",
                        "properties": {"email": {"type": "string"}, "phone": {"type": "string"}},
                        "additionalProperties": False,
                    },
                },
                "required": ["id", "name"],
                "additionalProperties": False,
            },
            "due_date": {"type": "string", "pattern": "^[0-9]{4}-[0-9]{2}-[0-9]{2}$"},
            "escalation": {
                "type": "object",
                "properties": {
                    "level": {"type": "integer", "minimum": 1, "maximum": 3},
                    "notify_manager": {"type": "boolean"},
                    "sla_hours": {"type": "integer", "minimum": 1},
                },
                "required": ["level"],
                "additionalProperties": False,
            },
        },
        "required": ["title"],
        "additionalProperties": False,
    },
    # Realistic data, from full to minimal, as the article recommends (1-5 per tool).
    input_examples=(
        {
            "title": "Login page returns 500 error",
            "priority": "critical",
            "labels": ["bug", "authentication", "production"],
            "reporter": {
                "id": "USR-12345",
                "name": "Jane Smith",
                "contact": {"email": "jane@acme.com", "phone": "+1-555-0123"},
            },
            "due_date": "2024-11-06",
            "escalation": {"level": 2, "notify_manager": True, "sla_hours": 4},
        },
        {
            "title": "Add dark mode support",
            "labels": ["feature-request", "ui"],
            "reporter": {"id": "USR-67890", "name": "Alex Chen"},
        },
        {"title": "Update API documentation"},
    ),
    handler=create_ticket,
    defer_loading=True,
    requires_approval=True,
)

# ---------------------------------------------------------------- long-tail deferred tools


def _obj(props: JSON, required: list[str]) -> JSON:
    return {
        "type": "object",
        "properties": props,
        "required": required,
        "additionalProperties": False,
    }


def _crm_lookup(args: JSON) -> JSON:
    n = _stable_int(args["company"], mod=900)
    return {
        "company": args["company"],
        "account_id": f"ACC-{n:04d}",
        "tier": ["startup", "growth", "enterprise"][n % 3],
        "owner": data.EMPLOYEES[n % 80].name,
    }


def _crm_deals(args: JSON) -> list[JSON]:
    owner = args.get("owner_id", "any")
    return [
        {
            "deal_id": f"DL-{_stable_int(owner, str(i), mod=9999):04d}",
            "amount_usd": 5000 * (i + 1),
            "stage": ["discovery", "proposal", "negotiation"][i % 3],
        }
        for i in range(3)
    ]


def _calendar_events(args: JSON) -> list[JSON]:
    day = args["date"]
    return [
        {"title": "Standup", "start": f"{day}T09:30", "end": f"{day}T09:45"},
        {"title": "Design review", "start": f"{day}T14:00", "end": f"{day}T15:00"},
    ]


def _free_slot(args: JSON) -> JSON:
    day = datetime.fromisoformat(args["date"])
    start = day.replace(hour=11)
    return {
        "start": start.isoformat(timespec="minutes"),
        "end": (start + timedelta(minutes=args["duration_minutes"])).isoformat(timespec="minutes"),
    }


def _docs_search(args: JSON) -> list[JSON]:
    q = args["query"]
    return [
        {
            "doc_id": f"DOC-{_stable_int(q, str(i), mod=999):03d}",
            "title": f"{q.title()} guide {i + 1}",
        }
        for i in range(3)
    ]


def _pto(args: JSON) -> JSON:
    return {
        "employee_id": args["employee_id"],
        "pto_days_remaining": _stable_int(args["employee_id"], mod=21),
    }


def _hr_employee(args: JSON) -> JSON:
    emp = data.EMPLOYEES_BY_ID.get(args["employee_id"])
    if emp is None:
        raise ValueError(f"no employee with id {args['employee_id']}")
    return emp.as_dict()


def _issues(args: JSON) -> list[JSON]:
    repo = args["repo"]
    return [{"number": 100 + i, "title": f"Issue {i + 1} in {repo}"} for i in range(3)]


def _create_pr(args: JSON) -> JSON:
    return {
        "repo": args["repo"],
        "number": 500 + _stable_int(args["title"], mod=400),
        "state": "open",
    }


def _post_message(args: JSON) -> JSON:
    return {"channel": args["channel"], "ok": True}


_RATES = {"USD": 1.0, "EUR": 0.92, "GBP": 0.79, "INR": 83.2, "JPY": 151.0}


def _fx(args: JSON) -> JSON:
    rate = _RATES[args["to"]] / _RATES[args["from"]]
    return {"from": args["from"], "to": args["to"], "rate": round(rate, 6)}


def _convert(args: JSON) -> JSON:
    rate = _RATES[args["to"]] / _RATES[args["from"]]
    return {"amount": round(args["amount"] * rate, 2), "currency": args["to"]}


_CURRENCY = {"type": "string", "enum": list(_RATES)}
_DATE = {"type": "string", "pattern": "^[0-9]{4}-[0-9]{2}-[0-9]{2}$", "description": "YYYY-MM-DD"}
_EMP = {"type": "string", "pattern": "^emp_[0-9]+$"}

DEFERRED_TOOLS = [
    CREATE_TICKET,
    ToolSpec(
        "crm_lookup_customer",
        "Look up a customer account by company name: tier, account id and account owner.",
        _obj({"company": {"type": "string"}}, ["company"]),
        _crm_lookup,
        "crm",
        defer_loading=True,
    ),
    ToolSpec(
        "crm_list_open_deals",
        "List open sales deals, optionally for one owner, with amount and stage.",
        _obj({"owner_id": _EMP}, []),
        _crm_deals,
        "crm",
        defer_loading=True,
    ),
    ToolSpec(
        "calendar_list_events",
        "List calendar events on a given day.",
        _obj({"date": _DATE}, ["date"]),
        _calendar_events,
        "calendar",
        defer_loading=True,
    ),
    ToolSpec(
        "calendar_find_free_slot",
        "Find the first free meeting slot of a given length on a day.",
        _obj(
            {"date": _DATE, "duration_minutes": {"type": "integer", "minimum": 15, "maximum": 480}},
            ["date", "duration_minutes"],
        ),
        _free_slot,
        "calendar",
        defer_loading=True,
    ),
    ToolSpec(
        "docs_search",
        "Search the internal knowledge base and wiki for documents.",
        _obj({"query": {"type": "string"}}, ["query"]),
        _docs_search,
        "docs",
        defer_loading=True,
    ),
    ToolSpec(
        "hr_get_employee",
        "Get an employee's profile (name, department, level) by id.",
        _obj({"employee_id": _EMP}, ["employee_id"]),
        _hr_employee,
        "hr",
        defer_loading=True,
    ),
    ToolSpec(
        "hr_get_pto_balance",
        "Get an employee's remaining paid time off (PTO / vacation) days.",
        _obj({"employee_id": _EMP}, ["employee_id"]),
        _pto,
        "hr",
        defer_loading=True,
    ),
    ToolSpec(
        "github_list_open_issues",
        "List open GitHub issues in a repository.",
        _obj({"repo": {"type": "string", "pattern": "^[\\w.-]+/[\\w.-]+$"}}, ["repo"]),
        _issues,
        "engineering",
        defer_loading=True,
    ),
    ToolSpec(
        "github_create_pull_request",
        "Open a GitHub pull request from a branch.",
        _obj(
            {
                "repo": {"type": "string"},
                "head": {"type": "string"},
                "base": {"type": "string"},
                "title": {"type": "string"},
            },
            ["repo", "head", "base", "title"],
        ),
        _create_pr,
        "engineering",
        defer_loading=True,
        requires_approval=True,
        input_examples=(
            {
                "repo": "acme/api",
                "head": "fix/login-500",
                "base": "main",
                "title": "Fix 500 on login when session cookie is stale",
            },
        ),
    ),
    ToolSpec(
        "slack_post_message",
        "Post a message to a Slack channel.",
        _obj(
            {
                "channel": {"type": "string", "pattern": "^#[a-z0-9_-]+$"},
                "text": {"type": "string"},
            },
            ["channel", "text"],
        ),
        _post_message,
        "messaging",
        defer_loading=True,
        requires_approval=True,
        input_examples=({"channel": "#eng-oncall", "text": "Deploy 2024.11.06 is rolling back."},),
    ),
    ToolSpec(
        "finance_get_exchange_rate",
        "Get the exchange rate between two currencies.",
        _obj({"from": _CURRENCY, "to": _CURRENCY}, ["from", "to"]),
        _fx,
        "finance",
        defer_loading=True,
    ),
    ToolSpec(
        "finance_convert_currency",
        "Convert an amount of money from one currency to another.",
        _obj(
            {"amount": {"type": "number"}, "from": _CURRENCY, "to": _CURRENCY},
            ["amount", "from", "to"],
        ),
        _convert,
        "finance",
        defer_loading=True,
    ),
]


def build_registry(settings: Settings | None = None) -> ToolRegistry:
    """The demo catalog (plus ~350 generated tools when ``ATU_CATALOG=large``), and the
    custom search tool when ``ATU_TOOL_SEARCH=custom``."""
    settings = settings or Settings()
    extra = large_catalog_tools() if settings.catalog == "large" else []
    registry = ToolRegistry([*PROGRAMMATIC_TOOLS, *DEFERRED_TOOLS, *extra])
    if settings.tool_search is ToolSearchMode.CUSTOM:
        registry.register(make_search_tool(s for s in registry.specs if s.defer_loading))
    return registry
