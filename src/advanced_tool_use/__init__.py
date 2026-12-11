"""Production-style starter for Claude's advanced tool use patterns."""

from .agent import AgentError, AgentResult, ToolAgent
from .config import Settings, ToolSearchMode
from .registry import ToolOutcome, ToolRegistry, ToolSpec

__all__ = [
    "AgentError",
    "AgentResult",
    "Settings",
    "ToolAgent",
    "ToolOutcome",
    "ToolRegistry",
    "ToolSearchMode",
    "ToolSpec",
]
__version__ = "0.1.0"
