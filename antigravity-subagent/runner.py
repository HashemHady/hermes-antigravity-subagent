"""Unmodified Antigravity CLI (`agy`) subagent runners (Headless NDJSON + ACP JSON-RPC).

Both transports execute the official unmodified `agy` runtime as an autonomous subagent:
- `agy` keeps all of its native tools and executes its own agent loop end-to-end.
- Zero credential access: relies strictly on `agy`'s own cached interactive login.
- Zero tool stripping or raw model proxying.
"""

from __future__ import annotations

import json
import os
import re
import select
import signal
import subprocess
import tempfile
import time
from collections.abc import Callable
from typing import Any

from .config import (
    PluginConfig,
    READ_ONLY_ROLES,
    SubagentResult,
    SubagentTaskSpec,
    build_sanitized_env,
    resolve_agy_binary,
)
from .diagnostics import (
    DiagnosticError,
    classify_cli_failure,
    err_dangerous_disabled,
    err_interrupted,
    err_no_result,
    err_not_authenticated,
    err_not_installed,
    err_permission_denied,
    err_timeout,
)

ProgressCallback = Callable[[str], None]
InterruptCheck = Callable[[], bool]

_ROLE_GUIDANCE: dict[str, str] = {
    "implement": (
        "You are operating as an autonomous engineering subagent. Inspect the codebase, "
        "implement the requested changes cleanly, run relevant tests/checks, and report "
        "exact verification results."
    ),
    "plan": (
        "You are operating in read-only planning mode. Do NOT modify files or run mutating commands. "
        "Inspect the repository and produce a concrete, actionable implementation plan."
    ),
    "research": (
        "You are operating in read-only research mode. Do NOT modify files or run mutating commands. "
        "Investigate thoroughly and return grounded findings with exact file paths and evidence."
    ),
    "review": (
        "You are operating in read-only code review mode. Do NOT modify files or run mutating commands. "
        "Review the code/diff for bugs, regressions, edge cases, and security issues with concrete references."
    ),
}

_READ_ONLY_TOOLS_NOTE = (
    "Shell commands are denied in this mode: use only your file reading and search tools. "
    "Put the complete answer in your final message, not in a separate plan or artifact file."
)
_NO_SHELL_NOTE = (
    "Shell commands are denied in this mode, and attempting one ends the run. Edit files with your "
    "editing tools, do not run tests, and list the exact commands the parent agent should run to verify."
)
_IMPLEMENT_WITHOUT_SHELL = (
    "You are operating as an autonomous engineering subagent. Inspect the codebase, "
    "implement the requested changes cleanly, and report exactly what you changed."
)

_DOSSIER_FOOTER = (
    "\n\nWhen finishing, include brief sections at the end of your response if applicable:\n"
    "### Key Decisions\n"
    "### Pitfalls & Fixes\n"
    "### Reusable Patterns\n"
    "### Verification\n"
)


def build_subagent_prompt(spec: SubagentTaskSpec, *, shell_allowed: bool = True) -> str:
    """Compose a self-contained subagent task brief for unmodified `agy`."""
    role = spec.role if spec.role in _ROLE_GUIDANCE else "implement"
    guidance = _ROLE_GUIDANCE[role]
    if role in READ_ONLY_ROLES:
        guidance = f"{guidance} {_READ_ONLY_TOOLS_NOTE}"
    elif not shell_allowed:
        guidance = f"{_IMPLEMENT_WITHOUT_SHELL} {_NO_SHELL_NOTE}"
    parts = [
        guidance,
        f"\n## Goal\n{spec.goal.strip()}",
    ]
    if spec.context and spec.context.strip():
        parts.append(f"\n## Context from Parent Agent\n{spec.context.strip()}")
    if spec.json_schema is None:
        parts.append(_DOSSIER_FOOTER)
    return "\n".join(parts)


def extract_learning_dossier(response_text: str) -> dict[str, Any]:
    """Extract compact structured takeaways from the subagent's summary for Hermes memory/skills."""
    if not response_text or not response_text.strip():
        return {}

    section_map = {
        "key decisions": "decisions",
        "decisions": "decisions",
        "pitfalls & fixes": "pitfalls_and_fixes",
        "pitfalls and fixes": "pitfalls_and_fixes",
        "reusable patterns": "reusable_patterns",
        "verification": "verification",
    }
    heading_re = re.compile(r"^#{2,4}\s+(.+?)\s*$")
    dossier: dict[str, list[str]] = {}
    current_key: str | None = None

    for raw_line in response_text.splitlines():
        match = heading_re.match(raw_line)
        if match:
            normalized = match.group(1).strip().lower()
            current_key = section_map.get(normalized)
            if current_key and current_key not in dossier:
                dossier[current_key] = []
            continue
        if current_key is not None:
            cleaned = raw_line.strip()
            if cleaned:
                cleaned = re.sub(r"^[-*•]\s+", "", cleaned)
                if cleaned.lower() not in {"none", "n/a", "none."}:
                    dossier[current_key].append(cleaned)

    return {k: v[:8] for k, v in dossier.items() if v}


def terminate_process_group(proc: subprocess.Popen[Any], grace_seconds: float = 3.0) -> None:
    """Cleanly terminate a child process and its entire POSIX process group."""
    if proc.poll() is not None:
        return
    try:
        if os.name != "nt":
            os.killpg(proc.pid, signal.SIGTERM)
        else:
            proc.terminate()
    except ProcessLookupError:
        return
    except OSError:
        try:
            proc.terminate()
        except OSError:
            return

    deadline = time.monotonic() + grace_seconds
    while time.monotonic() < deadline and proc.poll() is None:
        time.sleep(0.05)

    # Also reached when the leader exited: children that ignored SIGTERM may still be in the group.

    try:
        if os.name != "nt":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        pass


def build_headless_argv(
    agy_bin: str,
    prompt: str,
    spec: SubagentTaskSpec,
    cfg: PluginConfig,
) -> list[str]:
    """Construct the exact official `agy -p` command line.

    Strictly uses unmodified `agy` CLI flags: never passes tool-stripping custom agents
    or inert MCP proxies.
    """
    argv: list[str] = [agy_bin]

    is_read_only = spec.role in READ_ONLY_ROLES
    if is_read_only:
        argv.extend(["--mode", "plan"])
    else:
        mode = cfg.implement_mode
        if mode == "dangerous":
            if not cfg.allow_dangerous:
                raise ValueError(
                    "implement_mode='dangerous' requires explicit allow_dangerous=true in plugin settings."
                )
            argv.append("--dangerously-skip-permissions")
        elif mode == "auto":
            argv.extend(["--mode", "auto", "--sandbox"])
        elif mode == "accept-edits":
            argv.extend(["--mode", "accept-edits"])
            if cfg.use_sandbox:
                argv.append("--sandbox")
        else:
            # 'default' mode
            if cfg.use_sandbox:
                argv.append("--sandbox")

    model = (spec.model or cfg.default_model).strip()
    if model:
        argv.extend(["--model", model])

    effort = (spec.effort or cfg.default_effort).strip().lower()
    if effort:
        argv.extend(["--effort", effort])

    if spec.conversation_id and spec.conversation_id.strip():
        argv.extend(["--conversation", spec.conversation_id.strip()])

    if spec.json_schema is not None:
        schema_arg = (
            spec.json_schema
            if isinstance(spec.json_schema, str)
            else json.dumps(spec.json_schema, separators=(",", ":"))
        )
        argv.extend(["--output-format", "json", "--json-schema", schema_arg])
    else:
        argv.extend(["--output-format", "stream-json"])

    if spec.timeout_seconds > 0:
        argv.extend(["--print-timeout", f"{int(spec.timeout_seconds)}s"])

    argv.extend(["-p", prompt])
    return argv


class _NonBlockingLineReader:
    """Line reader backed by raw `os.read` + `select.select` (no hidden TextIOWrapper buffering)."""

    def __init__(self, stream: Any) -> None:
        self._stream = stream
        self._fd: int | None = None if os.name == "nt" else stream.fileno()
        self._buf = bytearray()
        self.eof = False

    def read_line(self, timeout: float = 0.25) -> str | None:
        """Return the next decoded line, or None if timed out / EOF."""
        nl = self._buf.find(b"\n")
        if nl != -1:
            raw = bytes(self._buf[: nl + 1])
            del self._buf[: nl + 1]
            return raw.decode("utf-8", errors="replace")

        if self.eof:
            if self._buf:
                raw = bytes(self._buf)
                self._buf.clear()
                return raw.decode("utf-8", errors="replace")
            return None

        if self._fd is None:
            raw = self._stream.readline()
            if not raw:
                self.eof = True
                return None
            return raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)

        ready, _, _ = select.select([self._fd], [], [], timeout)
        if not ready:
            return None

        chunk = os.read(self._fd, 65536)
        if not chunk:
            self.eof = True
            if self._buf:
                raw = bytes(self._buf)
                self._buf.clear()
                return raw.decode("utf-8", errors="replace")
            return None

        self._buf.extend(chunk)
        nl = self._buf.find(b"\n")
        if nl != -1:
            raw = bytes(self._buf[: nl + 1])
            del self._buf[: nl + 1]
            return raw.decode("utf-8", errors="replace")
        return None


def _read_stderr(handle: Any) -> str:
    """Read the stderr spool file. A file, unlike a pipe, cannot fill up and block `agy`."""
    try:
        handle.seek(0)
        return handle.read().decode("utf-8", errors="replace").strip()
    except (OSError, ValueError):
        return ""


def _unwrap_event(event: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Return `(kind, body)` for one stdout object.

    `stream-json` nests each body under its event name (`{"event": "result", "result": {...}}`);
    `json` prints the bare result object.
    """
    kind = event.get("event")
    if isinstance(kind, str) and isinstance(event.get(kind), dict):
        return kind, event[kind]
    if "status" in event and ("response" in event or "error" in event):
        return "result", event
    return str(kind or ""), event


def _denied_action_names(envelope: dict[str, Any]) -> list[str]:
    raw = envelope.get("denied_actions")
    names = [
        str(item.get("action") or item.get("display_name") or "tool") if isinstance(item, dict) else str(item)
        for item in (raw if isinstance(raw, list) else [])
    ]
    return list(dict.fromkeys(names))


def _is_auth_error(text: str) -> bool:
    lower = text.lower()
    return any(
        needle in lower
        for needle in (
            "authentication required",
            "not authenticated",
            "please sign in",
            "run `agy` to sign in",
            "unauthenticated",
        )
    )


def _result_from_diag(
    diag: DiagnosticError,
    spec: SubagentTaskSpec,
    *,
    effective_workdir: str,
    transport: str,
    conversation_id: str = "",
    response: str = "",
    model: str = "",
    duration_seconds: float = 0.0,
    num_turns: int = 0,
    usage: dict[str, Any] | None = None,
) -> SubagentResult:
    return SubagentResult(
        status=diag.status,
        goal=spec.goal,
        role=spec.role,
        workdir=effective_workdir,
        transport=transport,
        response=response,
        error=diag.format_text(),
        error_code=diag.code,
        fix_steps=list(diag.fix_steps),
        conversation_id=conversation_id,
        model=model,
        duration_seconds=duration_seconds,
        num_turns=num_turns,
        usage=usage or {},
    )


def run_headless(
    spec: SubagentTaskSpec,
    cfg: PluginConfig,
    *,
    effective_workdir: str,
    on_progress: ProgressCallback | None = None,
    is_interrupted: InterruptCheck | None = None,
) -> SubagentResult:
    """Execute one subagent task via official headless `agy -p`."""
    start = time.monotonic()
    agy_bin = resolve_agy_binary(cfg.agy_command)
    if not agy_bin:
        return _result_from_diag(
            err_not_installed(cfg.agy_command),
            spec,
            effective_workdir=effective_workdir,
            transport="headless",
        )

    shell_allowed = spec.role not in READ_ONLY_ROLES and cfg.implement_mode in {"auto", "dangerous"}
    prompt = build_subagent_prompt(spec, shell_allowed=shell_allowed)
    try:
        argv = build_headless_argv(agy_bin, prompt, spec, cfg)
    except ValueError:
        return _result_from_diag(
            err_dangerous_disabled(),
            spec,
            effective_workdir=effective_workdir,
            transport="headless",
        )

    env = build_sanitized_env(cfg.extra_env_allowlist)
    stderr_file = tempfile.TemporaryFile()
    popen_kwargs: dict[str, Any] = {
        "cwd": effective_workdir,
        "env": env,
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": stderr_file,
    }
    if os.name != "nt":
        popen_kwargs["start_new_session"] = True

    try:
        proc = subprocess.Popen(argv, **popen_kwargs)
    except OSError as exc:
        stderr_file.close()
        return SubagentResult(
            status="failed",
            goal=spec.goal,
            role=spec.role,
            workdir=effective_workdir,
            transport="headless",
            error=f"Failed to spawn '{agy_bin}': {exc}",
        )

    stdout_lines: list[str] = []
    saw_event = False
    text_fragments: list[str] = []
    final_envelope: dict[str, Any] | None = None
    conversation_id = spec.conversation_id or ""
    # `agy` enforces --print-timeout itself and reports cleanly; this is the backstop.
    deadline = start + max(15, spec.timeout_seconds) + 10
    exited_at: float | None = None
    last_progress_at = 0.0
    timed_out = False
    interrupted = False

    def _emit(msg: str) -> None:
        nonlocal last_progress_at
        if on_progress is None:
            return
        now = time.monotonic()
        if now - last_progress_at >= 2.0:
            last_progress_at = now
            try:
                on_progress(msg)
            except Exception:
                pass

    try:
        assert proc.stdout is not None
        reader = _NonBlockingLineReader(proc.stdout)
        while True:
            if is_interrupted is not None and is_interrupted():
                interrupted = True
                terminate_process_group(proc)
                break

            now = time.monotonic()
            if now >= deadline:
                timed_out = True
                terminate_process_group(proc)
                break

            line = reader.read_line(timeout=0.25)
            if line is None:
                if proc.poll() is not None:
                    if reader.eof:
                        break
                    # A leftover child can hold stdout open after `agy` itself exits.
                    exited_at = exited_at or now
                    if now - exited_at >= 2.0:
                        break
                continue

            stripped = line.strip()
            if not stripped:
                continue
            stdout_lines.append(stripped)

            try:
                event = json.loads(stripped)
            except json.JSONDecodeError:
                text_fragments.append(stripped + "\n")
                continue

            if not isinstance(event, dict):
                continue

            saw_event = True
            kind, body = _unwrap_event(event)
            found_id = body.get("conversation_id") or event.get("conversation_id")
            if found_id:
                conversation_id = str(found_id)

            if kind == "result":
                final_envelope = body
            elif kind == "step_update":
                step_type = body.get("step_type")
                if step_type == "tool" and body.get("state") == "ACTIVE":
                    _emit(f"[agy] running {body.get('tool_name') or 'tool'}...")
                elif step_type == "agent_response" and isinstance(body.get("text_delta"), str):
                    text_fragments.append(body["text_delta"])

        returncode = proc.wait(timeout=5.0) if proc.poll() is None else proc.returncode
    finally:
        if proc.poll() is None:
            terminate_process_group(proc)
        if proc.stdout is not None:
            proc.stdout.close()
        stderr_text = _read_stderr(stderr_file)
        stderr_file.close()

    elapsed = time.monotonic() - start

    if interrupted:
        return _result_from_diag(
            err_interrupted(conversation_id),
            spec,
            effective_workdir=effective_workdir,
            transport="headless",
            conversation_id=conversation_id,
            response="".join(text_fragments).strip(),
            duration_seconds=elapsed,
        )

    if timed_out:
        return _result_from_diag(
            err_timeout(spec.timeout_seconds, conversation_id),
            spec,
            effective_workdir=effective_workdir,
            transport="headless",
            conversation_id=conversation_id,
            response="".join(text_fragments).strip(),
            duration_seconds=elapsed,
        )

    # Parse single JSON envelope when `--output-format json` emitted multi-line JSON.
    if final_envelope is None and stdout_lines and not saw_event:
        joined = "\n".join(stdout_lines)
        try:
            parsed = json.loads(joined)
            if isinstance(parsed, dict):
                final_envelope = parsed
        except json.JSONDecodeError:
            pass

    if final_envelope is not None:
        raw_status = str(final_envelope.get("status", "")).upper()
        conv_id = str(final_envelope.get("conversation_id") or conversation_id)
        response_text = str(final_envelope.get("response") or "".join(text_fragments)).strip()
        err_text = str(final_envelope.get("error") or "").strip()
        usage = final_envelope.get("usage") if isinstance(final_envelope.get("usage"), dict) else {}
        num_turns = int(final_envelope.get("num_turns") or 0)
        structured = final_envelope.get("structured_output")
        denied = _denied_action_names(final_envelope)

        if raw_status == "SUCCESS" and not err_text and not response_text and structured is None:
            return _result_from_diag(
                err_permission_denied(denied, read_only=spec.role in READ_ONLY_ROLES)
                if denied
                else err_no_result(stderr_text),
                spec,
                effective_workdir=effective_workdir,
                transport="headless",
                conversation_id=conv_id,
                model=spec.model or cfg.default_model,
                duration_seconds=elapsed,
                num_turns=num_turns,
                usage=usage,
            )

        if raw_status == "SUCCESS" and not err_text:
            return SubagentResult(
                status="completed",
                goal=spec.goal,
                role=spec.role,
                workdir=effective_workdir,
                transport="headless",
                response=response_text,
                conversation_id=conv_id,
                model=spec.model or cfg.default_model,
                duration_seconds=elapsed,
                num_turns=num_turns,
                usage=usage,
                structured_output=structured,
                learning_dossier=extract_learning_dossier(response_text),
                warnings=[f"agy was denied these actions: {', '.join(denied)}"] if denied else [],
            )

        combined_err = err_text or stderr_text or f"agy exited with status={raw_status} (rc={returncode})"
        if final_envelope.get("finished_reason") == "print_timeout":
            diag = err_timeout(spec.timeout_seconds, conv_id)
        else:
            diag = classify_cli_failure(combined_err, transport="headless", model=spec.model or cfg.default_model)
        return _result_from_diag(
            diag,
            spec,
            effective_workdir=effective_workdir,
            transport="headless",
            conversation_id=conv_id,
            response=response_text,
            model=spec.model or cfg.default_model,
            duration_seconds=elapsed,
            num_turns=num_turns,
            usage=usage,
        )

    # Fallback: plain text or non-zero exit without JSON envelope.
    combined_text = "".join(text_fragments).strip()
    if returncode == 0 and combined_text and not saw_event:
        return SubagentResult(
            status="completed",
            goal=spec.goal,
            role=spec.role,
            workdir=effective_workdir,
            transport="headless",
            response=combined_text,
            conversation_id=conversation_id,
            model=spec.model or cfg.default_model,
            duration_seconds=elapsed,
            learning_dossier=extract_learning_dossier(combined_text),
        )

    if returncode == 0:
        diag = err_no_result(stderr_text or "The event stream ended without a result event.")
    else:
        err_msg = stderr_text or combined_text or f"agy exited with code {returncode}"
        diag = classify_cli_failure(err_msg, transport="headless", model=spec.model or cfg.default_model)
    return _result_from_diag(
        diag,
        spec,
        effective_workdir=effective_workdir,
        transport="headless",
        conversation_id=conversation_id,
        response=combined_text if saw_event else "",
        duration_seconds=elapsed,
    )


_READ_ONLY_ACP_KINDS = frozenset({"read", "search", "fetch", "think"})


def _select_acp_permission_option(
    params: dict[str, Any],
    *,
    is_read_only: bool,
    implement_mode: str,
    use_sandbox: bool = True,
) -> tuple[dict[str, Any], bool]:
    """Answer an ACP permission request. Returns `(result, allowed)`.

    - Read-only roles allow only tool kinds known to be read-only; unknown kinds are denied.
    - Implement roles allow requests, since the user approved launching a write-capable subagent,
      except in strict `default` mode, or when a command asks to leave the enabled sandbox.
    """
    options = params.get("options") if isinstance(params.get("options"), list) else []
    tool_call = params.get("toolCall") if isinstance(params.get("toolCall"), dict) else {}
    kind = str(tool_call.get("kind") or "").strip().lower()
    call_args: dict[str, Any] = {}
    for key in ("args", "rawInput"):
        if isinstance(tool_call.get(key), dict):
            call_args.update({k: v for k, v in tool_call[key].items() if v})

    def _pick(preferred_kinds: tuple[str, ...]) -> str | None:
        for pref in preferred_kinds:
            for opt in options:
                if isinstance(opt, dict) and str(opt.get("kind", "")).lower() == pref:
                    opt_id = opt.get("optionId") or opt.get("id")
                    if opt_id:
                        return str(opt_id)
        return None

    if is_read_only or implement_mode == "default":
        allow_request = kind in _READ_ONLY_ACP_KINDS
    else:
        allow_request = not (use_sandbox and call_args.get("BypassSandbox"))

    if allow_request:
        chosen = _pick(("allow_once", "allow_always", "allow"))
    else:
        chosen = _pick(("reject_once", "reject_always", "reject", "deny"))

    if chosen:
        return {"outcome": {"outcome": "selected", "optionId": chosen}}, allow_request
    return {"outcome": {"outcome": "cancelled"}}, False


def run_acp(
    spec: SubagentTaskSpec,
    cfg: PluginConfig,
    *,
    effective_workdir: str,
    on_progress: ProgressCallback | None = None,
    is_interrupted: InterruptCheck | None = None,
) -> SubagentResult:
    """Execute one autonomous subagent task over official `agy acp` (ACP v1 JSON-RPC stdio).

    `agy acp` owns the entire agent loop and executes all of its native tools directly.
    """
    start = time.monotonic()
    if spec.json_schema is not None:
        # `--json-schema` is a native headless CLI feature; route directly there.
        return run_headless(
            spec,
            cfg,
            effective_workdir=effective_workdir,
            on_progress=on_progress,
            is_interrupted=is_interrupted,
        )

    agy_bin = resolve_agy_binary(cfg.agy_command)
    if not agy_bin:
        return _result_from_diag(
            err_not_installed(cfg.agy_command),
            spec,
            effective_workdir=effective_workdir,
            transport="acp",
        )

    is_read_only = spec.role in READ_ONLY_ROLES
    mode = "plan" if is_read_only else cfg.implement_mode
    if mode == "dangerous" and not cfg.allow_dangerous:
        return _result_from_diag(
            err_dangerous_disabled(),
            spec,
            effective_workdir=effective_workdir,
            transport="acp",
        )

    argv = [agy_bin, "acp", "--process-per-session"]
    sandboxed = not is_read_only and mode != "dangerous" and (cfg.use_sandbox or mode == "auto")
    if sandboxed:
        argv.append("--sandbox")
    if mode == "dangerous":
        argv.append("--dangerously-skip-permissions")
    env = build_sanitized_env(cfg.extra_env_allowlist)
    stderr_file = tempfile.TemporaryFile()
    popen_kwargs: dict[str, Any] = {
        "cwd": effective_workdir,
        "env": env,
        "stdin": subprocess.PIPE,
        "stdout": subprocess.PIPE,
        "stderr": stderr_file,
    }
    if os.name != "nt":
        popen_kwargs["start_new_session"] = True

    try:
        proc = subprocess.Popen(argv, **popen_kwargs)
    except OSError as exc:
        stderr_file.close()
        return SubagentResult(
            status="failed",
            goal=spec.goal,
            role=spec.role,
            workdir=effective_workdir,
            transport="acp",
            error=f"Failed to spawn '{agy_bin} acp': {exc}",
        )

    assert proc.stdout is not None
    reader = _NonBlockingLineReader(proc.stdout)
    next_id = 0
    deadline = start + max(15, spec.timeout_seconds)
    chunks: list[str] = []
    session_id = spec.conversation_id or ""
    warnings: list[str] = []
    denied: list[str] = []
    last_progress_at = 0.0

    def _emit(msg: str) -> None:
        nonlocal last_progress_at
        if on_progress is None:
            return
        now = time.monotonic()
        if now - last_progress_at >= 2.0:
            last_progress_at = now
            try:
                on_progress(msg)
            except Exception:
                pass

    def _send(payload: dict[str, Any]) -> None:
        assert proc.stdin is not None
        data = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        proc.stdin.write(data)
        proc.stdin.flush()

    def _request(method: str, params: dict[str, Any]) -> dict[str, Any]:
        nonlocal next_id
        next_id += 1
        req_id = next_id
        _send({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})

        while True:
            if is_interrupted is not None and is_interrupted():
                raise InterruptedError("Subagent interrupted by user.")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"agy acp subagent exceeded timeout ({spec.timeout_seconds}s).")

            line = reader.read_line(timeout=0.25)
            if line is None:
                if reader.eof and proc.poll() is not None:
                    raise RuntimeError(f"agy acp closed stdout (rc={proc.returncode}).")
                continue

            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(msg, dict):
                continue

            # Handle server -> client JSON-RPC requests (e.g., permission requests)
            if "method" in msg and "id" in msg:
                srv_method = str(msg["method"])
                srv_params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
                if srv_method == "session/request_permission":
                    decision, allowed = _select_acp_permission_option(
                        srv_params,
                        is_read_only=is_read_only,
                        implement_mode=cfg.implement_mode,
                        use_sandbox=sandboxed,
                    )
                    if not allowed:
                        call = srv_params.get("toolCall") or {}
                        denied.append(str(call.get("title") or call.get("kind") or "tool")[:120])
                    _send({"jsonrpc": "2.0", "id": msg["id"], "result": decision})
                else:
                    _send(
                        {
                            "jsonrpc": "2.0",
                            "id": msg["id"],
                            "error": {"code": -32601, "message": f"Unsupported client method: {srv_method}"},
                        }
                    )
                continue

            # Handle notifications (streaming text & tool progress)
            if "method" in msg and "id" not in msg:
                if msg.get("method") == "session/update":
                    update = (msg.get("params") or {}).get("update") or {}
                    u_type = str(update.get("sessionUpdate") or "")
                    if u_type == "agent_message_chunk":
                        content = update.get("content") or {}
                        if isinstance(content, dict) and content.get("type") == "text":
                            txt = content.get("text")
                            if isinstance(txt, str):
                                chunks.append(txt)
                    elif u_type in {"tool_call", "tool_call_update"}:
                        title = update.get("title") or update.get("kind") or "tool"
                        _emit(f"[agy acp] {title}")
                continue

            # Match our pending request ID
            if msg.get("id") == req_id:
                if "error" in msg and msg["error"] is not None:
                    err = msg["error"]
                    code = err.get("code") if isinstance(err, dict) else None
                    err_msg = err.get("message") if isinstance(err, dict) else str(err)
                    if code == -32000 or _is_auth_error(str(err_msg)):
                        raise PermissionError(
                            f"Antigravity authentication required: {err_msg}. "
                            "Run `agy` or `agy acp --login` once in your terminal."
                        )
                    raise RuntimeError(f"ACP {method} error ({code}): {err_msg}")
                result = msg.get("result")
                return result if isinstance(result, dict) else {}

    try:
        _request(
            "initialize",
            {
                "protocolVersion": 1,
                "clientCapabilities": {},
                "clientInfo": {
                    "name": "hermes-antigravity-subagent",
                    "title": "Hermes Antigravity Subagent",
                    "version": "0.3.0",
                },
            },
        )

        if session_id:
            # A failed resume must surface: a silent new session would lose the context the caller asked for.
            _request(
                "session/load",
                {"sessionId": session_id, "cwd": effective_workdir, "mcpServers": []},
            )

        if not session_id:
            new_res = _request(
                "session/new",
                {"cwd": effective_workdir, "mcpServers": []},
            )
            session_id = str(new_res.get("sessionId") or "")

        model = (spec.model or cfg.default_model).strip()
        if model:
            _request("session/set_model", {"sessionId": session_id, "modelId": model})

        effort = (spec.effort or cfg.default_effort).strip().lower()
        if effort:
            try:
                _request(
                    "session/set_config_option",
                    {"sessionId": session_id, "configId": "thought_level", "value": effort},
                )
            except RuntimeError as exc:
                warnings.append(f"Reasoning effort '{effort}' was not applied: {exc}")

        if mode != "dangerous":
            _request("session/set_mode", {"sessionId": session_id, "modeId": mode})

        chunks.clear()  # session/load replays earlier messages; keep only this turn's answer
        prompt_text = build_subagent_prompt(spec, shell_allowed=mode != "default")
        prompt_res = _request(
            "session/prompt",
            {
                "sessionId": session_id,
                "prompt": [{"type": "text", "text": prompt_text}],
            },
        )
        elapsed = time.monotonic() - start
        response_text = "".join(chunks).strip()
        if not response_text and isinstance(prompt_res.get("text"), str):
            response_text = prompt_res["text"].strip()

        usage = prompt_res.get("usage") if isinstance(prompt_res.get("usage"), dict) else {}
        stop_reason = str(prompt_res.get("stopReason") or "end_turn")
        if stop_reason != "end_turn" or not response_text:
            if stop_reason == "end_turn" and denied:
                diag = err_permission_denied(denied, read_only=is_read_only)
            else:
                diag = err_no_result(f"stopReason={stop_reason}")
            return _result_from_diag(
                diag,
                spec,
                effective_workdir=effective_workdir,
                transport="acp",
                conversation_id=session_id,
                response=response_text,
                model=model,
                duration_seconds=elapsed,
                num_turns=1,
                usage=usage,
            )
        if denied:
            warnings.append(f"agy was denied these actions: {', '.join(dict.fromkeys(denied))}")

        return SubagentResult(
            status="completed",
            goal=spec.goal,
            role=spec.role,
            workdir=effective_workdir,
            transport="acp",
            response=response_text,
            conversation_id=session_id,
            model=model,
            duration_seconds=elapsed,
            num_turns=1,
            usage=usage,
            learning_dossier=extract_learning_dossier(response_text),
            warnings=warnings,
        )
    except InterruptedError:
        terminate_process_group(proc)
        return _result_from_diag(
            err_interrupted(session_id),
            spec,
            effective_workdir=effective_workdir,
            transport="acp",
            conversation_id=session_id,
            response="".join(chunks).strip(),
            duration_seconds=time.monotonic() - start,
        )
    except TimeoutError:
        terminate_process_group(proc)
        return _result_from_diag(
            err_timeout(spec.timeout_seconds, session_id),
            spec,
            effective_workdir=effective_workdir,
            transport="acp",
            conversation_id=session_id,
            response="".join(chunks).strip(),
            duration_seconds=time.monotonic() - start,
        )
    except PermissionError as exc:
        terminate_process_group(proc)
        return _result_from_diag(
            err_not_authenticated(str(exc)),
            spec,
            effective_workdir=effective_workdir,
            transport="acp",
            conversation_id=session_id,
            response="".join(chunks).strip(),
            duration_seconds=time.monotonic() - start,
        )
    except Exception as exc:
        terminate_process_group(proc)
        stderr_out = _read_stderr(stderr_file)
        err = f"{exc}" + (f" | stderr: {stderr_out}" if stderr_out else "")
        diag = classify_cli_failure(err, transport="acp", model=spec.model or cfg.default_model)
        return _result_from_diag(
            diag,
            spec,
            effective_workdir=effective_workdir,
            transport="acp",
            conversation_id=session_id,
            response="".join(chunks).strip(),
            duration_seconds=time.monotonic() - start,
        )
    finally:
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
        terminate_process_group(proc)
        proc.stdout.close()
        stderr_file.close()


def execute_subagent(
    spec: SubagentTaskSpec,
    cfg: PluginConfig,
    *,
    effective_workdir: str,
    on_progress: ProgressCallback | None = None,
    is_interrupted: InterruptCheck | None = None,
) -> SubagentResult:
    """Dispatch a task to the selected official unmodified `agy` transport."""
    transport = (spec.transport or cfg.transport).strip().lower()
    if transport == "acp":
        return run_acp(
            spec,
            cfg,
            effective_workdir=effective_workdir,
            on_progress=on_progress,
            is_interrupted=is_interrupted,
        )
    return run_headless(
        spec,
        cfg,
        effective_workdir=effective_workdir,
        on_progress=on_progress,
        is_interrupted=is_interrupted,
    )
