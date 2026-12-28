"""`delegation.backend: antigravity`: every `delegate_task` child runs in `agy` unless told otherwise.

Users who already route by model (advanced-delegation) do not need this backend: they pick
"Antigravity Subagent" as a route's provider instead.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from hermes_sdk.providers import DelegationProvider, DelegationRouteError, RouteContext

from .config import READ_ONLY_ROLES, VALID_ROLES, resolve_agy_binary
from .provider import PROVIDER_ID, READ_ONLY_PROVIDER_ID
from .provider.client import DEFAULT_MODEL

_ROLE_INSTRUCTIONS = {
    "plan": "Inspect the repository and return a concrete, actionable implementation plan.",
    "research": "Investigate thoroughly and return grounded findings with exact file paths and evidence.",
    "review": "Review for bugs, regressions, edge cases and security issues, with concrete file and line references.",
}


class AntigravityDelegationProvider(DelegationProvider):
    @property
    def name(self) -> str:
        return "antigravity"

    @property
    def display_name(self) -> str:
        return "Antigravity Subagent (agy)"

    @property
    def summary(self) -> str:
        return "Run delegated tasks in Google Antigravity (agy) on your Google AI plan; executor='hermes' opts a task out."

    def is_available(self) -> bool:
        return resolve_agy_binary(os.environ.get("AGY_COMMAND") or "agy") is not None

    def task_parameters(self, config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        return {
            "executor": {
                "type": "string",
                "enum": ["antigravity", "hermes"],
                "description": "'antigravity' (default) runs the task in Google Antigravity; 'hermes' uses a normal Hermes subagent.",
            },
            "agy_role": {
                "type": "string",
                "enum": list(VALID_ROLES),
                "description": "'implement' (default) can edit and run commands. 'plan', 'research' and 'review' are read-only.",
            },
            "agy_model": {
                "type": "string",
                "description": "Optional model ID exactly as listed by `agy models` (e.g., gemini-4-neon-high).",
            },
        }

    def description(self, config: Mapping[str, Any]) -> str:
        return (
            "Tasks run in Google Antigravity (agy) by default, with its own tools. Read-only roles cannot run shell "
            "commands, so put any `git diff` or log output they need in `context`. Set executor='hermes' for tasks "
            "that need Hermes' own tools."
        )

    def route_task(
        self, task: Mapping[str, Any], config: Mapping[str, Any], context: RouteContext | None = None
    ) -> dict[str, Any]:
        executor = str(task.get("executor") or "antigravity").strip().lower()
        if executor == "hermes":
            return dict(config)
        if executor != "antigravity":
            raise DelegationRouteError("executor must be 'antigravity' or 'hermes'.")
        role = str(task.get("agy_role") or "implement").strip().lower()
        if role not in VALID_ROLES:
            raise DelegationRouteError(f"agy_role must be one of {', '.join(VALID_ROLES)}.")
        model = str(task.get("agy_model") or self.settings(config).get("model") or DEFAULT_MODEL).strip()
        route: dict[str, Any] = {
            "provider": READ_ONLY_PROVIDER_ID if role in READ_ONLY_ROLES else PROVIDER_ID,
            "model": model,
            "label": f"antigravity:{role}",
        }
        if role in _ROLE_INSTRUCTIONS:
            route["instructions"] = _ROLE_INSTRUCTIONS[role]
        return route
