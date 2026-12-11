"""Deterministic in-memory demo data. Replace these lookups with your real services."""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

DEPARTMENTS = ("engineering", "sales", "marketing", "finance")
LEVELS = ("L3", "L4", "L5", "L6", "L7")
QUARTERS = {"Q1": (1, 3), "Q2": (4, 6), "Q3": (7, 9), "Q4": (10, 12)}
EXPENSE_CATEGORIES = ("travel", "lodging", "meals", "software", "conference")

TRAVEL_BUDGET_USD = {"L3": 5000, "L4": 7500, "L5": 10000, "L6": 15000, "L7": 25000}

_FIRST = (
    "Alice",
    "Bob",
    "Chen",
    "Divya",
    "Emeka",
    "Fatima",
    "Gita",
    "Hiro",
    "Ines",
    "Jamal",
    "Kofi",
    "Lena",
    "Mateo",
    "Nadia",
    "Omar",
    "Priya",
    "Quinn",
    "Ravi",
    "Sara",
    "Tomas",
)
_LAST = ("Shah", "Okafor", "Kim", "Rossi", "Nguyen", "Garcia", "Patel", "Muller", "Silva", "Lee")


@dataclass(frozen=True)
class Employee:
    id: str
    name: str
    department: str
    level: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "department": self.department,
            "level": self.level,
        }


def _build_employees() -> list[Employee]:
    rng = random.Random(7)
    people: list[Employee] = []
    n = 100
    for dept in DEPARTMENTS:
        for i in range(20):
            first, last = _FIRST[i], rng.choice(_LAST)
            people.append(Employee(f"emp_{n}", f"{first} {last}", dept, rng.choice(LEVELS)))
            n += 1
    return people


EMPLOYEES: list[Employee] = _build_employees()
EMPLOYEES_BY_ID = {e.id: e for e in EMPLOYEES}


def expenses_for(employee_id: str, year: int, quarter: str) -> list[dict[str, Any]]:
    """Roughly 100 line items per person per quarter, stable for a given input."""
    start_month, end_month = QUARTERS[quarter]
    rng = random.Random(f"{employee_id}:{year}:{quarter}")
    start = date(year, start_month, 1)
    end = date(year + (end_month == 12), (end_month % 12) + 1, 1)
    span = (end - start).days
    heavy_traveller = rng.random() < 0.3
    items = []
    for i in range(rng.randint(80, 120)):
        category = rng.choice(EXPENSE_CATEGORIES)
        base = {"travel": 160, "lodging": 140, "meals": 35, "software": 60, "conference": 300}
        amount = round(rng.uniform(0.3, 1.7) * base[category] * (2.2 if heavy_traveller else 1), 2)
        items.append(
            {
                "expense_id": f"{employee_id}-{quarter}-{i:03d}",
                "date": (start + timedelta(days=rng.randrange(span))).isoformat(),
                "category": category,
                "amount_usd": amount,
                "status": rng.choice(("approved", "approved", "approved", "pending")),
                "description": f"{category} expense #{i}",
            }
        )
    return items
