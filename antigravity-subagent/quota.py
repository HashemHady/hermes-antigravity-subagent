"""Read-only Antigravity diagnostics: version, login status, and quota via official `agy` CLI.

Never touches credential files, `.env`, `auth.json`, or OS keychains — delegates strictly to
official `agy` subcommands (`agy --version`, `agy login --status`, `agy usage --json`).
"""

from __future__ import annotations

import json
import subprocess
import threading
import time
from typing import Any

from .config import PluginConfig, build_sanitized_env, resolve_agy_binary
from .diagnostics import classify_cli_failure, err_not_authenticated, err_not_installed


class QuotaCache:
    """Thread-safe TTL cache for official `agy usage --json` snapshots."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cached_at: float = 0.0
        self._cached_key: str = ""
        self._cached_data: dict[str, Any] | None = None

    def get(self, cfg: PluginConfig, *, force_refresh: bool = False) -> dict[str, Any]:
        agy_bin = resolve_agy_binary(cfg.agy_command)
        if not agy_bin:
            diag = err_not_installed(cfg.agy_command)
            return {"available": False, **diag.to_dict()}

        now = time.monotonic()
        with self._lock:
            if (
                not force_refresh
                and self._cached_data is not None
                and self._cached_key == agy_bin
                and (now - self._cached_at) < cfg.quota_cache_ttl_seconds
            ):
                return {**self._cached_data, "cached": True}

        env = build_sanitized_env(cfg.extra_env_allowlist)
        try:
            proc = subprocess.run(
                [agy_bin, "usage", "--json"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
                stdin=subprocess.DEVNULL,
                env=env,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            diag = classify_cli_failure(f"Failed to run `{agy_bin} usage --json`: {exc}", transport=cfg.transport)
            return {"available": False, "binary": agy_bin, **diag.to_dict()}

        if proc.returncode != 0:
            raw_err = (proc.stderr or proc.stdout or "").strip() or f"exit code {proc.returncode}"
            diag = classify_cli_failure(raw_err, transport=cfg.transport)
            return {"available": False, "binary": agy_bin, **diag.to_dict()}

        raw = proc.stdout.strip()
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {"raw_output": raw}

        result: dict[str, Any] = {
            "available": True,
            "binary": agy_bin,
            "cached": False,
            "usage": parsed,
        }
        with self._lock:
            self._cached_at = time.monotonic()
            self._cached_key = agy_bin
            self._cached_data = dict(result)
        return result


def check_agy_version(cfg: PluginConfig) -> dict[str, Any]:
    """Run read-only `agy --version` to verify the official binary is installed."""
    agy_bin = resolve_agy_binary(cfg.agy_command)
    if not agy_bin:
        diag = err_not_installed(cfg.agy_command)
        return {"installed": False, "command": cfg.agy_command, "version": "", **diag.to_dict()}

    env = build_sanitized_env(cfg.extra_env_allowlist)
    try:
        proc = subprocess.run(
            [agy_bin, "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            stdin=subprocess.DEVNULL,
            env=env,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        diag = classify_cli_failure(str(exc), transport=cfg.transport)
        return {"installed": False, "command": agy_bin, "version": "", **diag.to_dict()}

    out = (proc.stdout or proc.stderr or "").strip()
    version_str = out.splitlines()[0] if out else ""
    if proc.returncode != 0:
        diag = classify_cli_failure(out or f"exit code {proc.returncode}", transport=cfg.transport)
        return {"installed": False, "command": agy_bin, "version": version_str, **diag.to_dict()}

    return {
        "installed": True,
        "command": agy_bin,
        "version": version_str,
    }


def check_agy_login(cfg: PluginConfig) -> dict[str, Any]:
    """Run official read-only `agy login --status` to check authentication without reading token files."""
    agy_bin = resolve_agy_binary(cfg.agy_command)
    if not agy_bin:
        diag = err_not_installed(cfg.agy_command)
        return {"installed": False, "logged_in": False, **diag.to_dict()}

    env = build_sanitized_env(cfg.extra_env_allowlist)
    try:
        proc = subprocess.run(
            [agy_bin, "login", "--status"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            stdin=subprocess.DEVNULL,
            env=env,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        diag = classify_cli_failure(str(exc), transport=cfg.transport)
        return {"installed": True, "logged_in": False, "binary": agy_bin, **diag.to_dict()}

    detail = (proc.stdout or proc.stderr or "").strip()
    if proc.returncode == 0:
        return {"installed": True, "logged_in": True, "binary": agy_bin, "detail": detail}

    lower = detail.lower()
    if any(tok in lower for tok in ("unknown command", "unknown flag", "unrecognized option")):
        return {
            "installed": True,
            "logged_in": None,  # Older CLI without `login --status`
            "binary": agy_bin,
            "detail": "Installed `agy` CLI did not recognize `login --status`; run `agy update`.",
        }

    diag = err_not_authenticated(detail)
    return {"installed": True, "logged_in": False, "binary": agy_bin, **diag.to_dict()}
