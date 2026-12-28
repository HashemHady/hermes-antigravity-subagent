"""Structured error classification and actionable remediation guidance for `antigravity-subagent`.

Every failure path produces a machine-readable `error_code`, a concise human-readable summary,
and concrete step-by-step `fix_steps` so users and Hermes both know exactly how to recover.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

INSTALL_URL = "https://antigravity.google/docs/getting-started?tab=cli"
PLANS_URL = "https://antigravity.google/docs/plans"
FAQ_URL = "https://antigravity.google/docs/faq"
SUPPORT_URL = "https://antigravity.google/support"


@dataclass(frozen=True, slots=True)
class DiagnosticError:
    """Structured error with remediation instructions."""

    code: str
    status: str  # "failed" | "auth_required" | "quota_exceeded" | "timeout" | "interrupted"
    message: str
    fix_steps: tuple[str, ...]
    detail: str = ""

    def format_text(self) -> str:
        lines = [f"[{self.code}] {self.message}"]
        if self.detail:
            lines.append(f"Details: {self.detail}")
        if self.fix_steps:
            lines.append("How to fix:")
            for idx, step in enumerate(self.fix_steps, start=1):
                lines.append(f"  {idx}. {step}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "error_code": self.code,
            "error": self.message,
            "fix_steps": list(self.fix_steps),
        }
        if self.detail:
            payload["error_detail"] = self.detail
        return payload


def err_not_installed(command: str) -> DiagnosticError:
    return DiagnosticError(
        code="AGY_NOT_INSTALLED",
        status="failed",
        message=f"Google Antigravity CLI (`{command}`) was not found on your PATH.",
        fix_steps=(
            f"Install the official Antigravity CLI from {INSTALL_URL}",
            "Verify installation in your terminal: `agy --version`",
            "Sign in once with your Google AI Pro account: `agy login`",
            "If `agy` is installed outside PATH, set `agy_command` to the output of `which agy` in Hermes Plugins -> antigravity-subagent -> Settings.",
        ),
    )


def err_not_authenticated(detail: str = "") -> DiagnosticError:
    return DiagnosticError(
        code="AGY_NOT_AUTHENTICATED",
        status="auth_required",
        message="Antigravity CLI (`agy`) is installed, but you are not signed in (or your session expired).",
        detail=detail,
        fix_steps=(
            "Sign in once in your terminal: `agy login` (or `agy login --no-browser` over SSH/remote terminals).",
            "Confirm sign-in succeeded: `agy login --status`",
            "Re-run your Hermes task (no restart needed; `agy` reuses its cached login automatically).",
        ),
    )


def err_quota_exceeded(detail: str = "") -> DiagnosticError:
    return DiagnosticError(
        code="AGY_QUOTA_EXHAUSTED",
        status="quota_exceeded",
        message="Your Google AI Pro / Antigravity quota window is currently exhausted.",
        detail=detail,
        fix_steps=(
            "Inspect remaining 5-hour/weekly quota and reset timer with `/agy quota` or `agy usage`.",
            "Switch this subagent route to a lighter Antigravity model (or wait for the reset timer shown in `/agy quota`).",
            "Route urgent tasks to a non-Antigravity model (`executor: 'hermes'` or another model route) until quota refreshes.",
        ),
    )


def err_model_unavailable(model: str = "", detail: str = "") -> DiagnosticError:
    label = f" (`{model}`)" if model else ""
    return DiagnosticError(
        code="AGY_MODEL_UNAVAILABLE",
        status="failed",
        message=f"The requested Antigravity model{label} is not available for your account or CLI version.",
        detail=detail,
        fix_steps=(
            "List models currently available to your account: `/agy models` or `agy models`.",
            f"Verify your Google AI Pro plan eligibility (standard free trials do not include all paid Pro models): {PLANS_URL}",
            "Update the model in Hermes Settings -> Models -> Subagents (or Plugins -> antigravity-subagent -> Settings).",
        ),
    )


def err_region_unavailable(detail: str = "") -> DiagnosticError:
    return DiagnosticError(
        code="AGY_REGION_UNAVAILABLE",
        status="failed",
        message="Google Antigravity is not available in your Google account's associated country/region.",
        detail=detail,
        fix_steps=(
            f"Check supported countries and regions: {FAQ_URL}",
            "Verify your Google account's country association in Google Terms of Service settings.",
        ),
    )


def err_account_restricted(detail: str = "") -> DiagnosticError:
    return DiagnosticError(
        code="AGY_ACCOUNT_RESTRICTED",
        status="failed",
        message="Your Antigravity access is currently restricted or suspended.",
        detail=detail,
        fix_steps=(
            f"Review status or submit an official appeal at {SUPPORT_URL} (Antigravity restrictions do not affect Gmail/Drive).",
        ),
    )


def err_unsupported_flags(transport: str, detail: str = "") -> DiagnosticError:
    alt = "acp" if transport == "headless" else "headless"
    return DiagnosticError(
        code="AGY_CLI_VERSION_MISMATCH",
        status="failed",
        message=f"Your installed `agy` CLI rejected one of the flags used by the `{transport}` transport.",
        detail=detail,
        fix_steps=(
            "Update Antigravity CLI to the latest version: `agy update`",
            f"Or switch `transport` to `{alt}` in Hermes Plugins -> antigravity-subagent -> Settings.",
            "If `--sandbox` is unsupported on your host OS, set `use_sandbox: false` in plugin settings.",
        ),
    )


def err_sandbox_unavailable(detail: str = "") -> DiagnosticError:
    return DiagnosticError(
        code="AGY_SANDBOX_UNAVAILABLE",
        status="failed",
        message="Antigravity's OS terminal sandbox is not available on this host.",
        detail=detail,
        fix_steps=(
            "Set `use_sandbox: false` and `implement_mode: accept-edits` in Hermes Plugins -> antigravity-subagent -> Settings.",
            "Consider enabling `default_worktree: true` to isolate edits in a detached git worktree instead.",
        ),
    )


def err_timeout(timeout_seconds: int, conversation_id: str = "") -> DiagnosticError:
    steps = [
        f"Increase `timeout_seconds` (currently {timeout_seconds}s) in Plugins -> antigravity-subagent -> Settings, or break the task into smaller subtasks.",
    ]
    if conversation_id:
        steps.insert(
            0,
            f"Resume right where `agy` left off by passing `conversation_id='{conversation_id}'` (or `agy_conversation_id`).",
        )
    return DiagnosticError(
        code="AGY_TIMEOUT",
        status="timeout",
        message=f"Antigravity subagent exceeded the {timeout_seconds}s timeout and its process group was cleanly terminated.",
        fix_steps=tuple(steps),
    )


def err_interrupted(conversation_id: str = "") -> DiagnosticError:
    steps = (
        (f"Resume later by passing `conversation_id='{conversation_id}'`.",)
        if conversation_id
        else ("Re-run the task when ready.",)
    )
    return DiagnosticError(
        code="AGY_INTERRUPTED",
        status="interrupted",
        message="Antigravity subagent was stopped on user request.",
        fix_steps=steps,
    )


def err_dangerous_disabled() -> DiagnosticError:
    return DiagnosticError(
        code="AGY_DANGEROUS_MODE_DISABLED",
        status="failed",
        message="implement_mode='dangerous' is blocked unless `allow_dangerous` is explicitly enabled.",
        fix_steps=(
            "Recommended: set `implement_mode` to `accept-edits` or `auto` in Plugins -> antigravity-subagent -> Settings.",
            "Only if you intentionally want unrestricted tool execution, enable `allow_dangerous: true` in plugin settings.",
        ),
    )


def err_workdir_invalid(detail: str) -> DiagnosticError:
    return DiagnosticError(
        code="AGY_WORKDIR_INVALID",
        status="failed",
        message="Invalid or disallowed working directory for Antigravity subagent.",
        detail=detail,
        fix_steps=(
            "Pass an existing project directory path via `workdir`.",
            "If `allowed_roots` is configured, add this repository root in Plugins -> antigravity-subagent -> Settings.",
        ),
    )


def err_worktree_failed(detail: str) -> DiagnosticError:
    return DiagnosticError(
        code="AGY_WORKTREE_FAILED",
        status="failed",
        message="Failed to create an isolated git worktree for the subagent.",
        detail=detail,
        fix_steps=(
            "Ensure the target directory is inside a git repository with at least one commit (`git status`).",
            "Or run without worktree isolation (`use_worktree: false` / `default_worktree: false`).",
        ),
    )


def err_readonly_violation(files: list[str]) -> DiagnosticError:
    preview = ", ".join(files[:10])
    return DiagnosticError(
        code="AGY_READ_ONLY_VIOLATION",
        status="failed",
        message="Read-only subagent check detected unexpected working-tree changes.",
        detail=f"Modified/untracked paths: {preview}",
        fix_steps=(
            "Inspect the unexpected changes with `git status` and `git diff`.",
            "Revert unwanted edits if needed, or re-run the task with role='implement' if file changes were intended.",
        ),
    )


def err_permission_denied(actions: list[str], *, read_only: bool) -> DiagnosticError:
    steps = (
        (
            "Re-run with instructions to use only file reads and searches; read-only roles cannot run shell commands.",
            "Or paste the command output the subagent needs into `context`.",
        )
        if read_only
        else (
            "Set `implement_mode: auto` in plugin settings so `agy` can run commands it judges safe, inside its sandbox.",
            "Or keep `accept-edits` and run the tests/commands yourself; check `files_changed` for edits already made.",
        )
    )
    return DiagnosticError(
        code="AGY_PERMISSION_DENIED",
        status="failed",
        message="`agy` stopped without an answer because a tool it needed was denied.",
        detail=f"Denied: {', '.join(actions)}" if actions else "",
        fix_steps=steps,
    )


def err_no_result(detail: str = "") -> DiagnosticError:
    return DiagnosticError(
        code="AGY_NO_RESULT",
        status="failed",
        message="`agy` ended without returning an answer.",
        detail=detail,
        fix_steps=(
            "Check `files_changed` for partial work, then resume with the returned `conversation_id` or re-run.",
        ),
    )


def err_conversation_not_found(detail: str = "") -> DiagnosticError:
    return DiagnosticError(
        code="AGY_CONVERSATION_NOT_FOUND",
        status="failed",
        message="The `agy` conversation to resume was not found.",
        detail=detail,
        fix_steps=(
            "Check the ID with `agy conversations list`.",
            "Or omit `conversation_id` to start a new conversation.",
        ),
    )


def classify_cli_failure(
    raw_error: str,
    *,
    transport: str = "headless",
    model: str = "",
) -> DiagnosticError:
    """Map raw stderr/ACP/envelope errors from `agy` into a structured DiagnosticError."""
    text = (raw_error or "").strip()
    lower = text.lower()

    if re.search(r"\b(conversation|session)\b.*\bnot found\b|\b(conversation|session) not found\b", lower):
        return err_conversation_not_found(text)

    if any(
        k in lower
        for k in (
            "authentication required",
            "not authenticated",
            "unauthenticated",
            "please sign in",
            "run `agy` to sign in",
            "login required",
            "not logged in",
            "credentials expired",
            "invalid_grant",
            "token expired",
            "code -32000",
        )
    ):
        return err_not_authenticated(text)

    if any(
        k in lower
        for k in (
            "quota exceeded",
            "quota exhausted",
            "resource_exhausted",
            "rate limit",
            "too many requests",
            "429",
            "5-hour limit",
            "weekly limit",
            "usage limit reached",
        )
    ):
        return err_quota_exceeded(text)

    if any(
        k in lower
        for k in (
            "model not found",
            "unknown model",
            "invalid model",
            "unsupported model",
            "not available on your plan",
            "plan does not include",
            "model_entitlement",
            "upgrade to google ai pro",
        )
    ):
        return err_model_unavailable(model=model, detail=text)

    if any(
        k in lower
        for k in (
            "not available in your country",
            "not available in your region",
            "geographical availability",
            "region_blocked",
            "unsupported region",
        )
    ):
        return err_region_unavailable(text)

    if any(
        k in lower
        for k in (
            "account suspended",
            "access suspended",
            "access restricted",
            "terms of service violation",
        )
    ):
        return err_account_restricted(text)

    if any(
        k in lower
        for k in (
            "sandbox is not available",
            "sandbox unavailable",
            "requires the terminal sandbox",
            "seatbelt",
        )
    ):
        return err_sandbox_unavailable(text)

    if any(
        k in lower
        for k in (
            "unknown flag",
            "flag provided but not defined",
            "unrecognized option",
            "unknown command",
            "invalid flag",
        )
    ):
        return err_unsupported_flags(transport=transport, detail=text)

    return DiagnosticError(
        code="AGY_EXECUTION_FAILED",
        status="failed",
        message="Antigravity (`agy`) subagent exited with an error.",
        detail=text or "No error details were returned by `agy`.",
        fix_steps=(
            "Run `/agy doctor` or `hermes agy-subagent doctor` to check `agy` binary, login, and quota.",
            "Try running `agy -p \"hello\"` directly in your terminal to inspect raw `agy` diagnostics.",
        ),
    )
