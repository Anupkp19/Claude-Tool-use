import json

from advanced_tool_use.config import Settings, ToolSearchMode
from advanced_tool_use.search import SEARCH_TOOL_NAME, ToolIndex
from advanced_tool_use.tools import catalog
from advanced_tool_use.tools.catalog import build_registry


def test_budget_tools_return_documented_shapes() -> None:
    reg = build_registry()
    members = json.loads(
        str(reg.execute("get_team_members", {"department": "engineering"}).content)
    )
    assert len(members) == 20
    assert set(members[0]) == {"id", "name", "department", "level"}

    rows = json.loads(
        str(
            reg.execute(
                "get_expenses", {"employee_id": members[0]["id"], "quarter": "Q3", "year": 2026}
            ).content
        )
    )
    assert len(rows) >= 80
    assert set(rows[0]) == {"expense_id", "date", "category", "amount_usd", "status", "description"}
    assert all(r["date"].startswith("2026-0") for r in rows)

    budget = json.loads(str(reg.execute("get_budget_by_level", {"level": "L5"}).content))
    assert budget["travel_budget_usd"] == 10000


def test_expenses_are_deterministic() -> None:
    reg = build_registry()
    args = {"employee_id": "emp_100", "quarter": "Q1", "year": 2026}
    assert reg.execute("get_expenses", args).content == reg.execute("get_expenses", args).content


def test_unknown_employee_is_an_error_result() -> None:
    out = build_registry().execute("get_expenses", {"employee_id": "emp_9", "quarter": "Q1"})
    assert out.is_error


def test_create_ticket_examples_follow_schema_and_ticket_is_stored() -> None:
    reg = build_registry()
    before = len(catalog.TICKETS)
    out = reg.execute("create_ticket", {"title": "Update API documentation"})
    assert not out.is_error
    assert json.loads(str(out.content))["ticket_id"].startswith("TCK-")
    assert len(catalog.TICKETS) == before + 1


def test_bm25_index_ranks_relevant_tool_first() -> None:
    reg = build_registry()
    index = ToolIndex(s for s in reg.specs if s.defer_loading)
    assert index.search("vacation days remaining pto")[0][0] == "hr_get_pto_balance"
    assert index.search("open a pull request")[0][0] == "github_create_pull_request"
    assert index.search("convert money currency")[0][0] == "finance_convert_currency"
    assert index.search("zzzz") == []


def test_custom_search_tool_returns_tool_references() -> None:
    reg = build_registry(Settings(tool_search=ToolSearchMode.CUSTOM))
    out = reg.execute(SEARCH_TOOL_NAME, {"query": "support ticket", "limit": 2})
    assert not out.is_error
    assert isinstance(out.content, list)
    assert out.content[0] == {"type": "tool_reference", "tool_name": "create_ticket"}
    assert len(out.content) <= 2

    miss = reg.execute(SEARCH_TOOL_NAME, {"query": "qqqq"})
    assert isinstance(miss.content, str)
