"""Google Antigravity (`agy`) as native Hermes subagents.

`provider/` runs delegated children; this module adds the delegation backend, the launch approval,
the direct tools and the `/agy` command. `agy` is always the official, unmodified CLI with its own
login: tokens are never read, its tools are never stripped, and it never serves Hermes' main chat.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Literal, Mapping

from pydantic import Field

from hermes_sdk import (
    CliArgument,
    CliContext,
    CliResult,
    CommandContext,
    HookContext,
    Plugin,
    ToolCall,
    ToolError,
    ToolParams,
    tool,
)
from hermes_sdk.hooks import RequestApproval, ToolProposed
from hermes_sdk.providers import interrupted as sdk_interrupted

from .config import (
    PluginConfig,
    READ_ONLY_ROLES,
    SubagentResult,
    SubagentTaskSpec,
    validate_workdir,
)
from .delegation import AntigravityDelegationProvider
from .diagnostics import (
    err_not_installed,
    err_readonly_violation,
    err_workdir_invalid,
    err_worktree_failed,
)
from .provider import PROVIDER_ALIASES, PROVIDER_ID, READ_ONLY_PROVIDER_ID, discover_live_agy_models
from .provider.host import delegation_settings
from .quota import QuotaCache, check_agy_login, check_agy_version
from .runner import execute_subagent
from .workspace import create_isolated_worktree, diff_since_snapshot, remove_worktree, snapshot_git

plugin = Plugin()
plugin.provider(AntigravityDelegationProvider(), optional=True)
plugin.skill(
    "antigravity-subagent",
    "skills/antigravity-subagent/SKILL.md",
    description="Guide for delegating coding, research, planning, and review work to unmodified `agy` subagents.",
)

_QUOTA_CACHE = QuotaCache()
_SESSIONS_LOCK = threading.Lock()
_STATE_KEY_SESSIONS = "agy_subagent_sessions_v1"
_MAX_STORED_SESSIONS = 40


# ── Typed Tool Parameter Schemas ────────────────────────────────────────────


class AgyDelegateParams(ToolParams):
    """Structured parameters for running an unmodified Antigravity (`agy`) subagent."""

    goal: str = Field(description="Clear, self-contained objective and acceptance criteria for the subagent.")
    context: str = Field(
        default="",
        description="Distilled Hermes memory, user preferences, architectural constraints, and file hints.",
    )
    workdir: str = Field(
        default="",
        description="Working directory for the subagent (defaults to the current session working directory).",
    )
    role: Literal["implement", "plan", "research", "review"] = Field(
        default="implement",
        description="Subagent role: 'implement' (code edits & tests) or read-only 'plan'/'research'/'review'.",
    )
    model: str = Field(
        default="",
        description="Optional model ID exactly as listed by `agy models` (e.g., gemini-4-neon-high).",
    )
    effort: Literal["", "none", "low", "medium", "high", "xhigh", "max"] = Field(
        default="",
        description="Optional Antigravity reasoning effort override.",
    )
    conversation_id: str = Field(
        default="",
        description="Optional previous `agy` conversation_id to resume with its full context & KV cache.",
    )
    transport: Literal["", "headless", "acp"] = Field(
        default="",
        description="Optional transport override ('headless' = `agy -p`, 'acp' = `agy acp`).",
    )
    json_schema: str | dict[str, Any] | None = Field(
        default=None,
        description="Optional JSON Schema object or path to enforce structured output (routes via `agy -p`).",
    )
    use_worktree: bool | None = Field(
        default=None,
        description="Run an 'implement' task in an isolated detached git worktree (defaults to plugin setting).",
    )
    timeout_seconds: int = Field(
        default=0,
        ge=0,
        le=3600,
        description="Optional timeout in seconds (0 uses the plugin default).",
    )


class AgySessionParams(ToolParams):
    """Manage recorded Antigravity subagent runs and isolated worktrees."""

    action: Literal["list", "inspect", "cleanup_worktree"] = Field(
        default="list",
        description="Action to perform: 'list' recent runs, 'inspect' one run_id, or 'cleanup_worktree'.",
    )
    run_id: str = Field(
        default="",
        description="Target run_id (required for 'inspect' and 'cleanup_worktree').",
    )
    force: bool = Field(
        default=False,
        description="Force git worktree removal even with uncommitted changes (for 'cleanup_worktree').",
    )


class AgyQuotaParams(ToolParams):
    """Query live Antigravity / Google AI Pro quota via official `agy usage --json`."""

    refresh: bool = Field(
        default=False,
        description="Bypass the short local cache and query `agy usage --json` immediately.",
    )


# ── Session Ledger Helpers (Profile-Scoped via services.state) ──────────────


def _load_sessions(services: Any) -> list[dict[str, Any]]:
    try:
        raw = services.state.get(_STATE_KEY_SESSIONS, [])
    except Exception:
        return []
    return list(raw) if isinstance(raw, list) else []


def _record_session(services: Any, run_id: str, result: SubagentResult) -> None:
    try:
        record = {
            "run_id": run_id,
            "timestamp": int(time.time()),
            "status": result.status,
            "role": result.role,
            "transport": result.transport,
            "goal": result.goal[:240],
            "workdir": result.workdir,
            "conversation_id": result.conversation_id,
            "worktree_path": result.worktree_path,
            "files_changed": result.files_changed[:50],
            "diff_stat": result.diff_stat[:1000],
            "duration_seconds": round(result.duration_seconds, 2),
            "error": result.error[:300] if result.error else "",
        }
        with _SESSIONS_LOCK:  # parallel tasks would otherwise overwrite each other's entry
            entries = [record, *_load_sessions(services)]
            services.state.set(_STATE_KEY_SESSIONS, entries[:_MAX_STORED_SESSIONS])
    except Exception:
        pass


# ── Core Subagent Execution Wrapper ─────────────────────────────────────────


def _run_single_agy_task(
    spec: SubagentTaskSpec,
    cfg: PluginConfig,
    *,
    services: Any,
    session: Any | None = None,
    is_interrupted: Any | None = None,
) -> tuple[str, SubagentResult]:
    """Validate workspace, optionally create git worktree, execute unmodified `agy`, inspect diff."""
    run_id = f"agy-{uuid.uuid4().hex[:10]}"
    try:
        resolved_dir = validate_workdir(spec.workdir, cfg.allowed_roots)
    except ValueError as exc:
        diag = err_workdir_invalid(str(exc))
        res = SubagentResult(
            status=diag.status,
            goal=spec.goal,
            role=spec.role,
            workdir=spec.workdir,
            transport=(spec.transport or cfg.transport),
            error=diag.format_text(),
            error_code=diag.code,
            fix_steps=list(diag.fix_steps),
        )
        _record_session(services, run_id, res)
        return run_id, res

    effective_workdir = resolved_dir
    worktree_root = ""
    wants_worktree = spec.use_worktree and spec.role not in READ_ONLY_ROLES
    warnings: list[str] = []
    if wants_worktree:
        if snapshot_git(resolved_dir).dirty:
            warnings.append("The worktree starts from the last commit; uncommitted changes were not included.")
        try:
            data_dir = Path(services.data_dir)
            effective_workdir, worktree_root = create_isolated_worktree(
                resolved_dir, data_dir, label=spec.task_label or spec.role
            )
        except Exception as exc:
            diag = err_worktree_failed(str(exc))
            res = SubagentResult(
                status=diag.status,
                goal=spec.goal,
                role=spec.role,
                workdir=resolved_dir,
                transport=(spec.transport or cfg.transport),
                error=diag.format_text(),
                error_code=diag.code,
                fix_steps=list(diag.fix_steps),
            )
            _record_session(services, run_id, res)
            return run_id, res

    before_snap = snapshot_git(effective_workdir)
    if spec.role in READ_ONLY_ROLES and not before_snap.is_git_repo:
        warnings.append("Not a readable git repository, so the read-only check could not run.")

    progress_msg_id: str | None = None

    def _on_progress(text: str) -> None:
        nonlocal progress_msg_id
        if session is None:
            return
        try:
            if progress_msg_id is None:
                posted = session.post(text)
                if getattr(posted, "ok", False) and getattr(posted, "message_id", None):
                    progress_msg_id = str(posted.message_id)
        except Exception:
            pass

    def _check_interrupted() -> bool:
        if is_interrupted is not None:
            try:
                if is_interrupted():
                    return True
            except Exception:
                pass
        return sdk_interrupted()

    res = execute_subagent(
        spec,
        cfg,
        effective_workdir=effective_workdir,
        on_progress=_on_progress,
        is_interrupted=_check_interrupted,
    )
    res.worktree_path = worktree_root
    res.warnings = [*warnings, *res.warnings]

    diff = diff_since_snapshot(effective_workdir, before_snap)
    res.files_changed = diff.files_changed
    res.diff_stat = diff.diff_stat

    # Enforce read-only role invariant: flag if a read-only run mutated tracked/untracked files.
    if spec.role in READ_ONLY_ROLES and diff.mutated:
        res.read_only_violation = True
        diag = err_readonly_violation(diff.files_changed)
        res.error = f"{res.error}\n{diag.format_text()}".strip() if res.error else diag.format_text()
        res.error_code = diag.code
        res.fix_steps = list(diag.fix_steps)
        if res.status == "completed":
            res.status = "failed"

    _record_session(services, run_id, res)
    return run_id, res


# ── Which delegated tasks can write ─────────────────────────────────────────


def _agy_routes(section: Mapping[str, Any]) -> dict[str, bool]:
    """advanced-delegation routes that run in `agy`: `{route name: can write}`."""
    block = (section.get("backends") or {}).get("model_map") or {}
    routes = {}
    for option in block.get("options") or ():
        provider_id = str(option.get("provider") or "").strip().lower() if isinstance(option, Mapping) else ""
        if provider_id in {PROVIDER_ID, *PROVIDER_ALIASES, READ_ONLY_PROVIDER_ID}:
            routes[str(option.get("name") or "").strip()] = provider_id != READ_ONLY_PROVIDER_ID
    return routes


def _writing_goals(args: Mapping[str, Any], section: Mapping[str, Any]) -> list[str]:
    """Goals in this `delegate_task` call that would run in a write-capable `agy`."""
    if str(args.get("action") or "spawn").strip().lower() != "spawn":
        return []
    tasks = args.get("tasks")
    tasks = [t for t in tasks if isinstance(t, Mapping)] if isinstance(tasks, list) and tasks else [args]
    backend = str(section.get("backend") or "default").strip().lower()
    if backend == "antigravity":
        writers = [
            t for t in tasks
            if str(t.get("executor") or "antigravity").lower() == "antigravity"
            and str(t.get("agy_role") or "implement").lower() not in READ_ONLY_ROLES
        ]
    elif backend == "model_map":
        routes = _agy_routes(section)
        default = str(((section.get("backends") or {}).get("model_map") or {}).get("default") or "").strip()
        writers = [t for t in tasks if routes.get(str(t.get("option") or "").strip() or default)]
    else:
        writers = tasks if str(section.get("provider") or "").lower() in {PROVIDER_ID, *PROVIDER_ALIASES} else []
    return [str(t.get("goal") or "").strip()[:100] for t in writers]


# ── Approval Hook (`tool.before_call`) ──────────────────────────────────────


@plugin.on(tool.before_call)
def gate_write_agy_subagents(ctx: HookContext, event: ToolProposed) -> RequestApproval | None:
    """Ask before launching `agy` subagents that can write. Choosing "always" stops further prompts."""
    cfg = PluginConfig.from_settings(ctx.services.settings)
    tool_name = getattr(event, "tool_name", "")
    if not (cfg.ask_before_launch if tool_name == "delegate_task" else cfg.require_approval):
        return None

    args = getattr(event, "args", {}) or {}
    if tool_name == "agy_delegate":
        # Must match AgyDelegateParams.role's default, which is what runs when `role` is omitted.
        if str(args.get("role") or "implement").strip().lower() in READ_ONLY_ROLES:
            return None
        goals = [str(args.get("goal") or "").strip()[:140]]
    elif tool_name == "delegate_task":
        try:
            goals = _writing_goals(args, delegation_settings())
        except Exception as exc:  # an unreadable config must not turn into a silent yes
            goals = [f"could not check the delegation settings ({exc})"]
    else:
        return None
    if not goals:
        return None
    return RequestApproval(
        message=(
            f"Launch {len(goals)} Antigravity (agy) subagent(s) that can edit files and run commands "
            f"(mode={cfg.implement_mode}, sandbox={cfg.use_sandbox}): {'; '.join(g for g in goals if g)}"
        ),
        rule_key="antigravity-subagent:implement",
    )


# ── Direct Model Tools ──────────────────────────────────────────────────────


@plugin.tool(
    summary="Delegate an autonomous task to unmodified Google Antigravity (`agy`)",
    emoji="🚀",
)
def agy_delegate(ctx: ToolCall, params: AgyDelegateParams) -> dict[str, Any] | ToolError:
    """Run an unmodified Google Antigravity (`agy`) subagent on your Google AI Pro quota.

    `agy` executes its own complete agent loop (file reads/edits, shell commands, tests, browser)
    in the target workspace and returns a structured result plus a `learning_dossier` (key decisions,
    pitfalls & fixes, reusable patterns, verification) so Hermes can persist learnings into its own
    memory and skills. Pass distilled context via `context`, or resume a prior subagent via
    `conversation_id`.
    """
    cfg = PluginConfig.from_settings(ctx.services.settings)
    workdir = params.workdir.strip() or str(getattr(ctx.session, "cwd", "") or Path.cwd())
    wants_worktree = cfg.default_worktree if params.use_worktree is None else bool(params.use_worktree)
    timeout = params.timeout_seconds if params.timeout_seconds > 0 else cfg.timeout_seconds

    spec = SubagentTaskSpec(
        goal=params.goal.strip(),
        context=params.context.strip(),
        workdir=workdir,
        role=params.role,
        model=params.model.strip() or cfg.default_model,
        effort=params.effort.strip() or cfg.default_effort,
        conversation_id=params.conversation_id.strip(),
        transport=params.transport.strip() or cfg.transport,
        json_schema=params.json_schema,
        use_worktree=wants_worktree,
        timeout_seconds=timeout,
        task_label=params.role,
    )

    run_id, res = _run_single_agy_task(
        spec,
        cfg,
        services=ctx.services,
        session=ctx.session,
        is_interrupted=lambda: ctx.interrupted,
    )
    payload = res.to_dict()
    payload["run_id"] = run_id

    if res.status in {"auth_required", "quota_exceeded"}:
        return ToolError(res.error or f"Antigravity subagent blocked ({res.status}).", payload)
    if res.status == "failed" and not res.response:
        return ToolError(res.error or "Antigravity subagent failed.", payload)
    return payload


@plugin.tool(
    summary="Inspect recent Antigravity (`agy`) subagent runs and manage isolated worktrees",
    emoji="📋",
)
def agy_session(ctx: ToolCall, params: AgySessionParams) -> dict[str, Any] | ToolError:
    """List recent `agy` subagent runs, inspect one run's diff/conversation_id, or remove a worktree."""
    entries = _load_sessions(ctx.services)

    if params.action == "list":
        return {"count": len(entries), "sessions": entries[:20]}

    run_id = params.run_id.strip()
    if not run_id:
        return ToolError("run_id is required for this action.")

    match = next((e for e in entries if e.get("run_id") == run_id), None)
    if match is None:
        return ToolError(f"Unknown Antigravity subagent run_id: '{run_id}'.")

    if params.action == "inspect":
        return {"session": match}

    if params.action == "cleanup_worktree":
        wt_path = str(match.get("worktree_path") or "").strip()
        if not wt_path:
            return ToolError(f"Run '{run_id}' did not create an isolated git worktree.")
        ok, message = remove_worktree(wt_path, force=params.force)
        if not ok:
            return ToolError(message, {"run_id": run_id, "worktree_path": wt_path})
        return {"ok": True, "run_id": run_id, "message": message}

    return ToolError(f"Unsupported action: '{params.action}'.")


@plugin.tool(
    summary="Check live Google AI Pro / Antigravity quota via `agy usage --json`",
    emoji="📊",
)
def agy_quota(ctx: ToolCall, params: AgyQuotaParams) -> dict[str, Any] | ToolError:
    """Check your remaining 5-hour and weekly Google AI Pro Antigravity quota via `agy usage --json`."""
    cfg = PluginConfig.from_settings(ctx.services.settings)
    data = _QUOTA_CACHE.get(cfg, force_refresh=params.refresh)
    if not data.get("available"):
        return ToolError(str(data.get("error") or "Unable to read Antigravity quota."), data)
    return data


# ── Interactive Slash Command (`/agy`) ──────────────────────────────────────


def _build_doctor_report(cfg: PluginConfig, services: Any) -> dict[str, Any]:
    """Run full read-only readiness diagnostics (binary, login, live models, quota, delegation)."""
    ver = check_agy_version(cfg)
    login = check_agy_login(cfg) if ver.get("installed") else {"installed": False, "logged_in": False}
    models = discover_live_agy_models(cfg.agy_command, force_refresh=True) if ver.get("installed") else []
    quota = _QUOTA_CACHE.get(cfg, force_refresh=True) if login.get("logged_in") is not False else {
        "available": False,
        "skipped": True,
    }
    section = delegation_settings()
    backend = str(section.get("backend") or "default")
    routes = _agy_routes(section)

    next_steps: list[str] = []
    if not ver.get("installed"):
        next_steps.extend(ver.get("fix_steps") or err_not_installed(cfg.agy_command).fix_steps)
    elif login.get("logged_in") is False:
        next_steps.extend(login.get("fix_steps") or ["Run `agy login` in your terminal."])
    elif backend != "antigravity" and not routes:
        next_steps.append(
            "Add a subagent route in Settings > Models > Subagents with provider 'Antigravity Subagent (agy)', "
            "or set `delegation.backend: antigravity`."
        )
    elif not models:
        next_steps.append("No models returned by `agy models` / `agy acp`. Run `agy update` and `agy models` to verify.")

    ready = bool(ver.get("installed")) and login.get("logged_in") is not False
    return {
        "ready": ready,
        "binary": ver,
        "login": login,
        "models_count": len(models),
        "models": [m["id"] for m in models],
        "quota": quota,
        "delegation": {
            "active_backend": backend,
            "configured_antigravity_routes": [f"{n}{'' if writes else ' (read-only)'}" for n, writes in routes.items()],
        },
        "config": {
            "transport": cfg.transport,
            "implement_mode": cfg.implement_mode,
            "use_sandbox": cfg.use_sandbox,
            "require_approval": cfg.require_approval,
        },
        "next_steps": next_steps,
    }


def _format_doctor_text(report: Mapping[str, Any]) -> str:
    ver = report["binary"]
    login = report["login"]
    models = report["models"]
    deleg = report["delegation"]
    cfg_info = report["config"]

    lines = ["Antigravity Subagent Doctor (`antigravity-subagent`):"]
    if ver.get("installed"):
        lines.append(f"  ✓ CLI binary: {ver.get('command')} ({ver.get('version') or 'version unknown'})")
    else:
        lines.append(f"  ✗ CLI binary: `{ver.get('command')}` not found on PATH")

    if not ver.get("installed"):
        lines.append("  - Login: skipped (install `agy` first)")
    elif login.get("logged_in") is True:
        detail = f" ({login['detail']})" if login.get("detail") else ""
        lines.append(f"  ✓ Login: signed in{detail}")
    elif login.get("logged_in") is None:
        lines.append(f"  ! Login: unable to verify via `agy login --status` ({login.get('detail', '')})")
    else:
        lines.append("  ✗ Login: not signed in")

    if ver.get("installed"):
        if models:
            preview = ", ".join(models[:8]) + (" ..." if len(models) > 8 else "")
            lines.append(f"  ✓ Live models ({len(models)}): {preview}")
        else:
            lines.append("  ! Live models: none discovered yet (sign in or run `agy models`)")

    lines.append(
        f"  • Delegation: backend={deleg['active_backend']} | "
        f"transport={cfg_info['transport']} | implement_mode={cfg_info['implement_mode']} | "
        f"sandbox={cfg_info['use_sandbox']} | approval={cfg_info['require_approval']}"
    )
    if deleg["configured_antigravity_routes"]:
        lines.append("  • Configured model_map routes: " + ", ".join(deleg["configured_antigravity_routes"]))

    if report["next_steps"]:
        lines.append("\nNext steps:")
        for idx, step in enumerate(report["next_steps"], start=1):
            lines.append(f"  {idx}. {step}")
    return "\n".join(lines)


@plugin.command("agy")
def handle_agy_command(ctx: CommandContext, raw_args: str) -> str:
    """Inspect Antigravity subagent health, live models, quota, or sessions (`/agy [status|doctor|models|quota|sessions]`)."""
    cfg = PluginConfig.from_settings(ctx.services.settings)
    sub = (raw_args or "status").strip().lower()

    if sub in {"status", "doctor", ""}:
        return _format_doctor_text(_build_doctor_report(cfg, ctx.services))

    if sub == "models":
        ver = check_agy_version(cfg)
        if not ver.get("installed"):
            return err_not_installed(cfg.agy_command).format_text()
        rows = discover_live_agy_models(cfg.agy_command, force_refresh=True)
        if not rows:
            login = check_agy_login(cfg)
            if login.get("logged_in") is False:
                return f"[{login.get('error_code')}] {login.get('error')}\n" + "\n".join(
                    f"  {i}. {s}" for i, s in enumerate(login.get("fix_steps", []), 1)
                )
            return "No models returned by `agy models` or `agy acp`. Try running `agy models` directly in your terminal."
        lines = [f"Live Antigravity models discovered from `{cfg.agy_command}` ({len(rows)}):"]
        for row in rows:
            note = f" — {row['note']}" if row.get("note") else ""
            lines.append(f"  - {row['id']}{note}")
        return "\n".join(lines)

    if sub == "quota":
        data = _QUOTA_CACHE.get(cfg, force_refresh=True)
        return json.dumps(data, indent=2)

    if sub == "sessions":
        sessions = _load_sessions(ctx.services)[:10]
        if not sessions:
            return "No Antigravity subagent runs recorded yet."
        lines = ["Recent Antigravity subagent runs:"]
        for s in sessions:
            cid = f" conv={s['conversation_id'][:12]}" if s.get("conversation_id") else ""
            lines.append(f"- {s['run_id']} [{s['status']}] ({s['role']}/{s['transport']}{cid}): {s['goal']}")
        return "\n".join(lines)

    return "Usage: /agy [status | doctor | models | quota | sessions]"


# ── Local CLI Subcommands (`hermes agy-subagent ...`) ───────────────────────


@plugin.cli_command("agy-subagent doctor", description="Check agy binary, login status, live models, and quota.")
def cli_doctor(ctx: CliContext, args: Mapping[str, Any]) -> CliResult:
    cfg = PluginConfig.from_settings(ctx.services.settings)
    report = _build_doctor_report(cfg, ctx.services)
    return CliResult(json.dumps(report, indent=2), status=0 if report["ready"] else 1)


@plugin.cli_command("agy-subagent models", description="List live models discovered from the installed `agy` CLI.")
def cli_models(ctx: CliContext, args: Mapping[str, Any]) -> CliResult:
    cfg = PluginConfig.from_settings(ctx.services.settings)
    ver = check_agy_version(cfg)
    if not ver.get("installed"):
        return CliResult(json.dumps(ver, indent=2), status=1)
    rows = discover_live_agy_models(cfg.agy_command, force_refresh=True)
    return CliResult(json.dumps({"models": rows}, indent=2), status=0 if rows else 1)


@plugin.cli_command(
    "agy-subagent quota",
    description="Print live Antigravity / Google AI Pro quota from `agy usage --json`.",
    arguments=(CliArgument("--refresh", flag=True, help="Bypass local cache."),),
)
def cli_quota(ctx: CliContext, args: Mapping[str, Any]) -> CliResult:
    cfg = PluginConfig.from_settings(ctx.services.settings)
    data = _QUOTA_CACHE.get(cfg, force_refresh=bool(args.get("refresh", False)))
    return CliResult(json.dumps(data, indent=2), status=0 if data.get("available") else 1)
