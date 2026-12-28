"""Antigravity as a native Hermes subagent provider.

Two entries appear in Settings > Models > Subagents: one that can edit, one that is read-only. A
subagent routed here is an ordinary Hermes subagent (background runs, list/steer/stop/continue,
worktrees, transcripts) whose work is done by one unmodified `agy acp` session; see `client.py`.
Models and login state come from the `agy` CLI. The main chat and helper calls are refused.
"""

from __future__ import annotations

import json
import os
import re
import select
import shutil
import signal
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from hermes_sdk import ModelServices, Plugin
from hermes_sdk.providers import ProviderProfile

from .client import DEFAULT_MODEL, SESSION_KEY, AgySubagentClient, classify

PROVIDER_ID = "antigravity-subagent"
PROVIDER_ALIASES = ("agy-subagent",)
READ_ONLY_PROVIDER_ID = "antigravity-subagent-readonly"
_SECRET_MARKERS = ("API_KEY", "SECRET", "TOKEN", "PASSWORD", "CREDENTIAL", "PRIVATE_KEY", "COOKIE", "AUTH")
_CACHE_TTL_SECONDS = 60.0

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
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
})

plugin = Plugin()


def _sanitized_env(extra: tuple[str, ...] = ()) -> dict[str, str]:
    allowed = _SAFE_ENV_KEYS | {name for name in extra if not any(m in name.upper() for m in _SECRET_MARKERS)}
    env = {k: v for k, v in os.environ.items() if k in allowed and v != ""}
    env.setdefault("HOME", str(Path.home()))
    return env


def _resolve_agy(command: str = "agy") -> str | None:
    cmd = (command or "agy").strip()
    if cmd == "agy":  # an explicitly configured command wins over the env override
        cmd = os.environ.get("AGY_COMMAND", "").strip() or "agy"
    if not cmd:
        return None
    expanded = os.path.expanduser(cmd)
    if os.path.sep in expanded or (os.path.altsep and os.path.altsep in expanded):
        p = Path(expanded)
        return str(p.resolve()) if p.is_file() and os.access(p, os.X_OK) else None
    return shutil.which(cmd)


def _normalize_model_row(item: Any) -> dict[str, str] | None:
    """Normalize a raw JSON entry from `agy models` or ACP `availableModels` into `{id, label, note}`."""
    if isinstance(item, str):
        mid = item.strip()
        return {"id": mid, "label": mid, "note": ""} if mid else None
    if not isinstance(item, Mapping):
        return None
    mid = str(item.get("id") or item.get("modelId") or item.get("model_id") or item.get("name") or "").strip()
    if not mid:
        return None
    label = str(item.get("label") or item.get("displayName") or item.get("display_name") or item.get("name") or mid).strip()
    note = str(item.get("note") or item.get("description") or item.get("tier") or "").strip()
    return {"id": mid, "label": label or mid, "note": note}


def parse_models_json(raw_text: str) -> list[dict[str, str]]:
    """Extract normalized model rows from JSON output (list or object envelope)."""
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError:
        return []

    candidates: list[Any] = []
    if isinstance(data, list):
        candidates = data
    elif isinstance(data, Mapping):
        for key in ("models", "availableModels", "available_models", "data", "items"):
            val = data.get(key)
            if isinstance(val, list):
                candidates = val
                break
            if isinstance(val, Mapping):
                for subkey in ("availableModels", "available_models", "models", "items"):
                    subval = val.get(subkey)
                    if isinstance(subval, list):
                        candidates = subval
                        break
                if candidates:
                    break

    seen: set[str] = set()
    rows: list[dict[str, str]] = []
    for item in candidates:
        row = _normalize_model_row(item)
        if row and row["id"] not in seen:
            seen.add(row["id"])
            rows.append(row)
    return rows


_HEADER_TOKENS = frozenset({"model", "models", "id", "name", "available", "alias", "description", "tier", "status"})
_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{1,80}$")


def parse_models_text(raw_text: str) -> list[dict[str, str]]:
    """Extract model IDs and descriptions from plain-text / tabular `agy models` output."""
    seen: set[str] = set()
    rows: list[dict[str, str]] = []

    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Strip ANSI escape codes and decorative bullets/markers (`*`, `-`, `•`, `✓`)
        line = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", line).strip()
        line = re.sub(r"^[\-\*•✓✔→>]+\s*", "", line).strip()
        if not line or set(line) <= set("-=_|+: "):
            continue
        if line.lower().startswith(("available models", "usage:", "use ", "run ", "error:", "warning:")):
            continue

        # Handle pipe-delimited markdown/CLI tables or multi-space/tab columns
        if "|" in line:
            cols = [c.strip() for c in line.strip("|").split("|") if c.strip()]
        else:
            cols = [c.strip() for c in re.split(r"\s{2,}|\t", line) if c.strip()]

        if not cols:
            continue
        first_token = cols[0].split()[0].strip("`\"'(),:")
        if not first_token or first_token.lower() in _HEADER_TOKENS:
            continue
        if not _MODEL_ID_RE.match(first_token):
            continue
        # Skip plain English sentences where the first word has no hyphen/digit/slash unless single-token ID
        if len(cols) == 1 and " " in cols[0]:
            rest_words = cols[0].split(None, 1)
            candidate = rest_words[0].strip("`\"'(),:")
            note = rest_words[1].strip(" -–—:") if len(rest_words) > 1 else ""
            if not any(ch in candidate for ch in ("-", "_", "/", ".")) and not any(ch.isdigit() for ch in candidate):
                continue
            mid = candidate
        else:
            mid = first_token
            note = " — ".join(cols[1:]) if len(cols) > 1 else ""

        if mid not in seen:
            seen.add(mid)
            rows.append({"id": mid, "label": mid, "note": note})

    return rows


def _discover_via_cli(agy_bin: str, env: Mapping[str, str], timeout: float = 8.0) -> list[dict[str, str]]:
    """Try `agy models --json` first, then plain `agy models`."""
    for args in (["models", "--json"], ["models"]):
        try:
            proc = subprocess.run(
                [agy_bin, *args],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                stdin=subprocess.DEVNULL,
                env=dict(env),
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return []

        if proc.returncode != 0:
            continue
        out = (proc.stdout or "").strip()
        if not out:
            continue
        rows = parse_models_json(out)
        if rows:
            return rows
        rows = parse_models_text(out)
        if rows:
            return rows
    return []


def _terminate_proc(proc: subprocess.Popen[Any]) -> None:
    if proc.stdin is not None:
        try:
            proc.stdin.close()
        except OSError:
            pass
    if proc.poll() is not None:
        return
    try:
        if os.name != "nt":
            os.killpg(proc.pid, signal.SIGTERM)
        else:
            proc.terminate()
    except OSError:
        pass
    try:
        proc.wait(timeout=1.5)
    except subprocess.TimeoutExpired:
        try:
            if os.name != "nt":
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
        except OSError:
            pass


def _discover_via_acp(agy_bin: str, env: Mapping[str, str], timeout: float = 8.0) -> list[dict[str, str]]:
    """Zero-inference ACP `initialize` + `session/new` probe to read `availableModels` from `agy acp`."""
    popen_kwargs: dict[str, Any] = {
        "stdin": subprocess.PIPE,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "env": dict(env),
    }
    if os.name != "nt":
        popen_kwargs["start_new_session"] = True

    try:
        proc = subprocess.Popen([agy_bin, "acp", "--process-per-session"], **popen_kwargs)
    except OSError:
        return []

    deadline = time.monotonic() + timeout
    buf = bytearray()
    fd = None if os.name == "nt" else proc.stdout.fileno()  # type: ignore[union-attr]

    def _send(obj: dict[str, Any]) -> None:
        assert proc.stdin is not None
        proc.stdin.write((json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8"))
        proc.stdin.flush()

    def _read_response(expected_id: int) -> dict[str, Any] | None:
        while time.monotonic() < deadline:
            nl = buf.find(b"\n")
            if nl != -1:
                line = bytes(buf[: nl + 1]).decode("utf-8", errors="replace").strip()
                del buf[: nl + 1]
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(msg, dict) and msg.get("id") == expected_id:
                    return msg
                continue

            if fd is None:
                assert proc.stdout is not None
                raw = proc.stdout.readline()
                if not raw:
                    return None
                buf.extend(raw)
                continue

            rem = max(0.05, min(0.25, deadline - time.monotonic()))
            ready, _, _ = select.select([fd], [], [], rem)
            if not ready:
                if proc.poll() is not None:
                    return None
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                return None
            buf.extend(chunk)
        return None

    try:
        _send({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": 1,
                "clientCapabilities": {},
                "clientInfo": {"name": "hermes-antigravity-subagent", "version": "0.3.1"},
            },
        })
        init_msg = _read_response(1)
        if not init_msg or "error" in init_msg:
            return []

        _send({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "session/new",
            "params": {"cwd": str(Path.cwd()), "mcpServers": []},
        })
        sess_msg = _read_response(2)
        if not sess_msg or not isinstance(sess_msg.get("result"), dict):
            return []

        return parse_models_json(json.dumps(sess_msg["result"]))
    except OSError:
        return []
    finally:
        _terminate_proc(proc)


class _LiveCatalogCache:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ts: float = 0.0
        self._binary: str = ""
        self._rows: list[dict[str, str]] = []

    def get(self, command: str = "agy", *, force_refresh: bool = False) -> list[dict[str, str]]:
        agy_bin = _resolve_agy(command)
        if not agy_bin:
            return []

        now = time.monotonic()
        with self._lock:
            if (
                not force_refresh
                and self._rows
                and self._binary == agy_bin
                and (now - self._ts) < _CACHE_TTL_SECONDS
            ):
                return list(self._rows)

        env = _sanitized_env()
        rows = _discover_via_cli(agy_bin, env)
        if not rows:
            rows = _discover_via_acp(agy_bin, env)

        with self._lock:
            if rows:
                self._ts = time.monotonic()
                self._binary = agy_bin
                self._rows = list(rows)
            return list(rows)


_CATALOG_CACHE = _LiveCatalogCache()


def discover_live_agy_models(command: str = "agy", *, force_refresh: bool = False) -> list[dict[str, str]]:
    """Public helper returning live `[{id, label, note}]` directly from the installed `agy` CLI."""
    return _CATALOG_CACHE.get(command, force_refresh=force_refresh)


def read_usage(command: str = "agy", timeout: float = 15.0) -> list[dict[str, Any]]:
    """Quota groups from `agy usage --json`: `[{name, buckets: [{name, remaining_fraction, reset_time}]}]`."""
    agy_bin = _resolve_agy(command)
    if not agy_bin:
        return []
    try:
        proc = subprocess.run([agy_bin, "usage", "--json"], capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=timeout, stdin=subprocess.DEVNULL, env=_sanitized_env(), check=False)
        groups = json.loads(proc.stdout)["command"]["data"]["groups"]
    except (OSError, subprocess.TimeoutExpired, ValueError, KeyError, TypeError):
        return []
    return [g for g in groups if isinstance(g, dict)] if isinstance(groups, list) else []


def _epoch(value: Any) -> float | None:
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def limit_reset(model: str, groups: list[dict[str, Any]]) -> float | None:
    """When the exhausted limit covering `model` resets; None when no covering limit reads as used up."""
    third_party = model.startswith(("claude", "gpt"))
    resets = [
        _epoch(bucket.get("reset_time"))
        for group in groups if ("claude" in str(group.get("name")).lower()) == third_party
        for bucket in group.get("buckets") or () if isinstance(bucket, dict) and (bucket.get("remaining_fraction") or 0) <= 0.01
    ]
    return max((r for r in resets if r), default=None)


class AntigravitySubagentProfile(ProviderProfile):
    """Runs delegated children in `agy`; `read_only` children cannot edit or run commands."""

    read_only = False
    data_dir = staticmethod(lambda: Path.home() / ".hermes" / "plugin-data" / PROVIDER_ID)

    def _configured_command(self) -> str:
        from . import host

        try:
            return str(host.plugin_settings().get("agy_command") or "").strip() or "agy"
        except Exception:  # config unreadable: the default command still works
            return "agy"

    def discover_models(self, **kwargs: Any) -> list[dict[str, Any]] | None:
        rows = discover_live_agy_models(self._configured_command(), force_refresh=bool(kwargs.get("force_refresh", False)))
        if not rows:
            return None
        return [{"id": DEFAULT_MODEL, "label": "agy default", "note": "The model selected in agy itself"}, *rows]

    def fetch_models(self, *, api_key: str | None = None, base_url: str | None = None, timeout: float = 8.0) -> list[str] | None:
        rows = self.discover_models()
        return [row["id"] for row in rows] if rows else None

    def setup_status(self, **kwargs: Any) -> dict[str, Any] | None:
        agy_bin = _resolve_agy(self._configured_command())
        status = {"available": bool(agy_bin), "logged_in": False, "plan": "", "login_command": "agy login"}
        if not agy_bin:
            return {**status, "detail": self.missing_command_hint()}
        try:
            proc = subprocess.run([agy_bin, "login", "--status"], capture_output=True, text=True, encoding="utf-8",
                                  errors="replace", timeout=8, stdin=subprocess.DEVNULL, env=_sanitized_env(), check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {**status, "detail": str(exc)}
        detail = (proc.stdout or proc.stderr or "").strip()
        return {**status, "logged_in": proc.returncode == 0, "detail": detail or "Run `agy login` in your terminal."}

    def missing_command_hint(self) -> str:
        return "Install the Antigravity CLI from https://antigravity.google/docs/getting-started?tab=cli, then run `agy login`."

    def supported_reasoning_efforts(self, model: str | None) -> tuple[str, ...]:
        return ()  # agy model IDs already name their effort (gemini-4-neon-high)

    def get_model_context_length(self, model: str) -> int:
        return 1_048_576  # agy manages and compacts its own context; Hermes must not compress it

    def get_usage_cost(self, model: str, usage: Any) -> dict[str, Any]:
        return {"amount_usd": 0.0, "status": "included", "label": "included", "notes": ("Antigravity plan quota",)}

    def fetch_account_usage(self, *, base_url: str | None = None, api_key: str | None = None) -> Any:
        from hermes_sdk.models import AccountUsage, UsageWindow

        windows = tuple(
            UsageWindow(
                label=f"{str(group.get('name') or 'Models').removesuffix(' models').removesuffix(' Models')}: "
                      f"{'week' if bucket.get('window') == 'weekly' else '5 hours'}",
                used_percent=round((1 - float(bucket["remaining_fraction"])) * 100, 1),
                reset_at=_epoch(bucket.get("reset_time")),
                scope="model",
            )
            for group in read_usage(self._configured_command())
            for bucket in group.get("buckets") or () if isinstance(bucket.get("remaining_fraction"), (int, float))
        )
        return AccountUsage(provider=self.name, title="Antigravity limits", fetched_at=time.time(), windows=windows,
                            unavailable_reason="" if windows else "`agy usage` returned no limits")

    def build_extra_body(self, *, session_id: str | None = None, **context: Any) -> dict[str, Any]:
        # Only an agent's own requests carry a session; helper calls (titles, compression) do not.
        return {SESSION_KEY: session_id} if session_id else {}

    def create_client(self, **client_kwargs: Any) -> Any:
        command = _resolve_agy(self._configured_command())
        if not command:
            raise RuntimeError(f"[AGY_NOT_INSTALLED] {self.missing_command_hint()}")
        return AgySubagentClient(
            command=command,
            read_only=self.read_only,
            data_dir=self.data_dir,
            environment=_sanitized_env,
            limit_reset=lambda model: limit_reset(model, read_usage(command)),
            base_url=str(client_kwargs.get("base_url") or self.base_url),
        )


class ReadOnlyAntigravityProfile(AntigravitySubagentProfile):
    read_only = True


def _profile(cls: type[AntigravitySubagentProfile], services: ModelServices, **fields: Any) -> ProviderProfile:
    profile = cls(
        auth_type="external_process",
        base_url=f"process://{fields['name']}",
        process_command="agy",
        process_args=("acp",),
        process_command_env_vars=("AGY_COMMAND",),
        login_args=("login",),
        fallback_models=(),
        supports_streaming=True,
        supports_health_check=False,
        supports_vision=True,
        strict_client=True,
        classify_api_error=classify,
        **fields,
    )
    if getattr(services, "data_dir", None) is not None:
        profile.data_dir = lambda: Path(services.data_dir)
    return profile


@plugin.model_provider
def register_antigravity_subagent_provider(services: ModelServices) -> ProviderProfile:
    return _profile(
        AntigravitySubagentProfile, services, name=PROVIDER_ID, aliases=PROVIDER_ALIASES,
        display_name="Antigravity Subagent (agy)",
        description="Subagents only: agy edits files and runs commands on your Google AI plan.",
    )


@plugin.model_provider
def register_read_only_provider(services: ModelServices) -> ProviderProfile:
    return _profile(
        ReadOnlyAntigravityProfile, services, name=READ_ONLY_PROVIDER_ID,
        display_name="Antigravity Subagent, read-only (agy)",
        description="Subagents only: agy reads and searches, but cannot edit files or run commands.",
    )
