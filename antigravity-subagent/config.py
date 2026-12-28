"""Configuration, environment sanitization, and shared models for antigravity-subagent.

ToS Invariants enforced across this package:
1. Zero credential inspection: never reads, copies, symlinks, or touches Antigravity OAuth tokens
   or OS keychains.
2. Unmodified harness: spawns only the official `agy` binary (`agy -p`, `agy acp`, `agy usage`,
   `agy --version`) with no patching or runtime bypass.
3. No raw model proxying: never disables or strips `agy`'s built-in tools and never attaches
   inert/parked MCP servers to bounce tool calls back into an external LLM loop.
4. Single-user local execution: runs strictly under the local user's own authenticated `agy` login.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

VALID_ROLES = ("implement", "plan", "research", "review")
READ_ONLY_ROLES = frozenset({"plan", "research", "review"})
VALID_EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")
VALID_TRANSPORTS = ("headless", "acp")
VALID_IMPLEMENT_MODES = ("accept-edits", "auto", "default", "dangerous")

# Safe minimal baseline environment variables forwarded to the unmodified `agy` subprocess.
# Hermes LLM API keys, messaging bot tokens, and vault secrets are intentionally excluded.
_SAFE_ENV_KEYS = frozenset({
    "HOME",
    "USER",
    "LOGNAME",
    "PATH",
    "SHELL",
    "TERM",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TMPDIR",
    "TMP",
    "TEMP",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_CACHE_HOME",
    "XDG_STATE_HOME",
    "XDG_RUNTIME_DIR",
    "COLORTERM",
    "NO_COLOR",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
})

# Explicit secret prefixes/names that are NEVER forwarded even if listed in extra_env_allowlist.
_FORBIDDEN_ENV_SUBSTRINGS = (
    "API_KEY",
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "CREDENTIAL",
    "PRIVATE_KEY",
    "COOKIE",
    "AUTH",
)


@dataclass(frozen=True, slots=True)
class PluginConfig:
    """Resolved runtime settings for antigravity-subagent."""

    agy_command: str = "agy"
    transport: str = "headless"
    default_model: str = ""
    default_effort: str = ""
    implement_mode: str = "accept-edits"
    use_sandbox: bool = True
    allow_dangerous: bool = False
    require_approval: bool = True
    ask_before_launch: bool = False
    default_worktree: bool = False
    allowed_roots: tuple[str, ...] = ()
    timeout_seconds: int = 600
    extra_env_allowlist: tuple[str, ...] = ()
    quota_cache_ttl_seconds: int = 60

    @classmethod
    def from_settings(cls, settings: Any | None) -> "PluginConfig":
        """Read settings safely from a Hermes SettingsService or plain mapping."""

        def _get(key: str, default: Any) -> Any:
            if settings is None:
                return default
            if isinstance(settings, Mapping):
                val = settings.get(key, default)
            else:
                val = settings.get(key, default)
            return default if val is None else val

        transport = str(_get("transport", "headless")).strip().lower()
        if transport not in VALID_TRANSPORTS:
            transport = "headless"

        implement_mode = str(_get("implement_mode", "accept-edits")).strip().lower()
        if implement_mode not in VALID_IMPLEMENT_MODES:
            implement_mode = "accept-edits"

        default_effort = str(_get("default_effort", "")).strip().lower()
        if default_effort and default_effort not in VALID_EFFORTS:
            default_effort = ""

        raw_roots = _get("allowed_roots", ())
        allowed_roots = tuple(
            str(Path(r).expanduser().resolve())
            for r in (raw_roots if isinstance(raw_roots, (list, tuple)) else ())
            if str(r).strip()
        )

        raw_extra = _get("extra_env_allowlist", ())
        extra_env_allowlist = tuple(
            str(name).strip()
            for name in (raw_extra if isinstance(raw_extra, (list, tuple)) else ())
            if str(name).strip()
        )

        try:
            timeout_seconds = max(15, min(3600, int(_get("timeout_seconds", 600))))
        except (TypeError, ValueError):
            timeout_seconds = 600

        try:
            quota_ttl = max(5, min(600, int(_get("quota_cache_ttl_seconds", 60))))
        except (TypeError, ValueError):
            quota_ttl = 60

        agy_command = str(_get("agy_command", "agy")).strip() or "agy"
        if agy_command == "agy":  # setting left at its default: honour the documented env override
            agy_command = os.environ.get("AGY_COMMAND", "").strip() or "agy"

        return cls(
            agy_command=agy_command,
            transport=transport,
            default_model=str(_get("default_model", "")).strip(),
            default_effort=default_effort,
            implement_mode=implement_mode,
            use_sandbox=bool(_get("use_sandbox", True)),
            allow_dangerous=bool(_get("allow_dangerous", False)),
            require_approval=bool(_get("require_approval", True)),
            ask_before_launch=bool(_get("ask_before_launch", False)),
            default_worktree=bool(_get("default_worktree", False)),
            allowed_roots=allowed_roots,
            timeout_seconds=timeout_seconds,
            extra_env_allowlist=extra_env_allowlist,
            quota_cache_ttl_seconds=quota_ttl,
        )


@dataclass(slots=True)
class SubagentTaskSpec:
    """Normalized request for one unmodified agy subagent run."""

    goal: str
    workdir: str
    context: str = ""
    role: str = "implement"
    model: str = ""
    effort: str = ""
    conversation_id: str = ""
    transport: str = ""
    json_schema: str | dict[str, Any] | None = None
    use_worktree: bool = False
    timeout_seconds: int = 600
    task_label: str = ""


@dataclass(slots=True)
class SubagentResult:
    """Structured result returned from a completed agy subagent execution."""

    status: str  # "completed" | "failed" | "timeout" | "interrupted" | "auth_required"
    goal: str
    role: str
    workdir: str
    transport: str
    response: str = ""
    error: str = ""
    error_code: str = ""
    fix_steps: list[str] = field(default_factory=list)
    conversation_id: str = ""
    model: str = ""
    duration_seconds: float = 0.0
    num_turns: int = 0
    usage: dict[str, Any] = field(default_factory=dict)
    structured_output: Any = None
    files_changed: list[str] = field(default_factory=list)
    diff_stat: str = ""
    worktree_path: str = ""
    read_only_violation: bool = False
    learning_dossier: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "status": self.status,
            "executor": "antigravity",
            "transport": self.transport,
            "role": self.role,
            "goal": self.goal,
            "workdir": self.workdir,
            "summary": self.response,
            "duration_seconds": round(self.duration_seconds, 2),
        }
        if self.conversation_id:
            payload["conversation_id"] = self.conversation_id
        if self.model:
            payload["model"] = self.model
        if self.num_turns:
            payload["num_turns"] = self.num_turns
        if self.usage:
            payload["usage"] = self.usage
        if self.structured_output is not None:
            payload["structured_output"] = self.structured_output
        if self.files_changed:
            payload["files_changed"] = self.files_changed
        if self.diff_stat:
            payload["diff_stat"] = self.diff_stat
        if self.worktree_path:
            payload["worktree_path"] = self.worktree_path
        if self.read_only_violation:
            payload["read_only_violation"] = True
        if self.learning_dossier:
            payload["learning_dossier"] = self.learning_dossier
        if self.warnings:
            payload["warnings"] = list(self.warnings)
        if self.error:
            payload["error"] = self.error
        if self.error_code:
            payload["error_code"] = self.error_code
        if self.fix_steps:
            payload["fix_steps"] = list(self.fix_steps)
        return payload


def resolve_agy_binary(command: str = "agy") -> str | None:
    """Resolve the official agy executable on PATH or absolute path without executing it."""
    cmd = (command or "agy").strip()
    if not cmd:
        return None
    expanded = os.path.expanduser(cmd)
    if os.path.sep in expanded or (os.path.altsep and os.path.altsep in expanded):
        path = Path(expanded)
        if path.is_file() and os.access(path, os.X_OK):
            return str(path.resolve())
        return None
    return shutil.which(cmd)


def build_sanitized_env(
    extra_allowlist: tuple[str, ...] = (),
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build a minimal, secret-stripped environment for spawning unmodified `agy`.

    Hermes provider keys, messaging tokens, and secrets are NEVER leaked to `agy`.
    `agy` uses its own local interactive login and HOME directory untouched.
    """
    source = os.environ if base_env is None else base_env
    sanitized: dict[str, str] = {}

    for key in _SAFE_ENV_KEYS:
        if key in source and source[key] != "":
            sanitized[key] = source[key]

    if "HOME" not in sanitized:
        sanitized["HOME"] = str(Path.home())

    for key in extra_allowlist:
        upper = key.upper()
        if any(bad in upper for bad in _FORBIDDEN_ENV_SUBSTRINGS):
            continue
        if key in source and source[key] != "":
            sanitized[key] = source[key]

    return sanitized


def validate_workdir(workdir: str, allowed_roots: tuple[str, ...] = ()) -> str:
    """Resolve and validate the subagent working directory against allowed_roots."""
    if not workdir or not workdir.strip():
        raise ValueError("Working directory must be a non-empty path.")
    resolved = Path(workdir).expanduser().resolve()
    if not resolved.exists() or not resolved.is_dir():
        raise ValueError(f"Working directory does not exist or is not a directory: {resolved}")
    if allowed_roots:
        allowed = [Path(r).expanduser().resolve() for r in allowed_roots]
        if not any(resolved == root or root in resolved.parents for root in allowed):
            raise ValueError(
                f"Working directory '{resolved}' is outside configured allowed_roots: "
                + ", ".join(str(r) for r in allowed)
            )
    return str(resolved)
