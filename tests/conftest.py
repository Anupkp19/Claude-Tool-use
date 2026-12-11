from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from advanced_tool_use.config import Settings


def text(t: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=t)


def tool_use(
    id_: str, name: str, input_: dict[str, Any], caller: str | None = None
) -> SimpleNamespace:
    block = SimpleNamespace(type="tool_use", id=id_, name=name, input=input_)
    if caller:
        block.caller = SimpleNamespace(type=caller, tool_id="srvtoolu_1")
    return block


def response(
    stop: str, *content: Any, container: str | None = None, **extra: Any
) -> SimpleNamespace:
    return SimpleNamespace(
        stop_reason=stop,
        content=list(content),
        usage=SimpleNamespace(
            input_tokens=10,
            output_tokens=5,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
        ),
        container=SimpleNamespace(id=container) if container else None,
        **extra,
    )


class FakeMessages:
    """Replays scripted responses and records each request's kwargs."""

    def __init__(self, *responses: Any) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        # Snapshot messages: the agent keeps appending to the same list.
        self.calls.append({**kwargs, "messages": [dict(m) for m in kwargs["messages"]]})
        return self._responses.pop(0)


@pytest.fixture
def settings() -> Settings:
    return Settings(max_iterations=6, tool_timeout_s=2.0)


@pytest.fixture(autouse=True)
def _isolated_ledger(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    """Never touch a real spend ledger from tests."""
    monkeypatch.setenv("ATU_LEDGER_PATH", str(tmp_path / "spend.json"))
