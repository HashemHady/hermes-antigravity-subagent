"""Unit, protocol, worktree, middleware, and ToS invariant tests for antigravity-subagent."""

from __future__ import annotations

import importlib.util
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

# Ensure Hermes SDK is importable when running via Hermes's venv python
REPO_ROOT = Path(__file__).resolve().parent.parent
PLUGIN_DIR = REPO_ROOT / "antigravity-subagent"


def _load_plugin_package():
    """Load the hyphenated `antigravity-subagent` directory as `antigravity_subagent`."""
    pkg_name = "antigravity_subagent"
    if pkg_name in sys.modules:
        return sys.modules[pkg_name]
    spec = importlib.util.spec_from_file_location(
        pkg_name,
        PLUGIN_DIR / "__init__.py",
        submodule_search_locations=[str(PLUGIN_DIR)],
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = mod
    spec.loader.exec_module(mod)
    return mod


pkg = _load_plugin_package()
from antigravity_subagent import config as cfg_mod  # noqa: E402
from antigravity_subagent import delegation as del_mod  # noqa: E402
from antigravity_subagent import diagnostics as diag_mod  # noqa: E402
from antigravity_subagent import quota as quota_mod  # noqa: E402
from antigravity_subagent import runner as runner_mod  # noqa: E402
from antigravity_subagent import workspace as ws_mod  # noqa: E402


def _write_exec_script(path: Path, body: str) -> str:
    path.write_text(f"#!{sys.executable}\n{body}\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return str(path)


class _FakeSettings(dict):
    def get(self, key: str, default: Any = None) -> Any:
        return super().get(key, default)


class _FakeState:
    def __init__(self) -> None:
        self._store: dict[str, Any] = {}

    def get(self, key: str, default: Any = None) -> Any:
        return self._store.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self._store[key] = value


def _make_services(tmp_path: Path, settings: dict[str, Any] | None = None, backend: str = "default"):
    host_settings = _FakeSettings({"delegation.backend": backend})
    profile_home = tmp_path / "profile_home"
    profile_home.mkdir(exist_ok=True)
    return SimpleNamespace(
        settings=_FakeSettings(settings or {}),
        host_settings=host_settings,
        state=_FakeState(),
        data_dir=tmp_path / "plugin_data",
        profile_home=profile_home,
    )


def _make_session(cwd: Path):
    posted: list[str] = []

    def _post(text: str):
        posted.append(text)
        return SimpleNamespace(ok=True, message_id=f"msg-{len(posted)}")

    return SimpleNamespace(cwd=str(cwd), post=_post, posted=posted)


# ── 1. ToS Compliance Invariants ────────────────────────────────────────────


def test_tos_static_invariants():
    """Verify plugin source never touches credentials, keychains, or raw model proxying hacks."""
    forbidden_patterns = (
        "antigravity-oauth-token",
        "Library/Keychains",
        "secret-tool",
        "<tool_call>",
        "cloudcode-pa.googleapis.com",
        "Parked-MCP",
        "inert_mcp",
    )
    py_files = sorted(PLUGIN_DIR.rglob("*.py"))
    assert py_files, "Expected plugin Python source files"
    for py_file in py_files:
        content = py_file.read_text(encoding="utf-8")
        for needle in forbidden_patterns:
            assert needle not in content, f"Forbidden ToS pattern '{needle}' found in {py_file.name}"


def test_sanitized_env_strips_hermes_secrets():
    dirty = {
        "HOME": "/Users/test",
        "PATH": "/usr/bin:/bin",
        "OPENAI_API_KEY": "sk-secret",
        "ANTHROPIC_API_KEY": "sk-ant-secret",
        "GEMINI_API_KEY": "AIza-secret",
        "TELEGRAM_BOT_TOKEN": "12345:secret",
        "MY_SAFE_FLAG": "1",
        "CUSTOM_AUTH_TOKEN": "must-not-pass",
    }
    env = cfg_mod.build_sanitized_env(
        extra_allowlist=("MY_SAFE_FLAG", "CUSTOM_AUTH_TOKEN", "OPENAI_API_KEY"),
        base_env=dirty,
    )
    assert env["HOME"] == "/Users/test"
    assert env["PATH"] == "/usr/bin:/bin"
    assert env["MY_SAFE_FLAG"] == "1"
    for secret_key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "TELEGRAM_BOT_TOKEN", "CUSTOM_AUTH_TOKEN"):
        assert secret_key not in env


def test_dangerous_mode_requires_explicit_opt_in():
    cfg = cfg_mod.PluginConfig(implement_mode="dangerous", allow_dangerous=False)
    spec = cfg_mod.SubagentTaskSpec(goal="Edit foo", workdir="/tmp", role="implement")
    with pytest.raises(ValueError, match="allow_dangerous=true"):
        runner_mod.build_headless_argv("/usr/local/bin/agy", "hello", spec, cfg)

    cfg_ok = cfg_mod.PluginConfig(implement_mode="dangerous", allow_dangerous=True)
    argv = runner_mod.build_headless_argv("/usr/local/bin/agy", "hello", spec, cfg_ok)
    assert "--dangerously-skip-permissions" in argv


def test_read_only_roles_enforce_plan_mode():
    cfg = cfg_mod.PluginConfig(implement_mode="accept-edits", use_sandbox=True)
    for role in ("plan", "research", "review"):
        spec = cfg_mod.SubagentTaskSpec(goal="Inspect code", workdir="/tmp", role=role)
        argv = runner_mod.build_headless_argv("/usr/local/bin/agy", "prompt", spec, cfg)
        assert "--mode" in argv
        assert argv[argv.index("--mode") + 1] == "plan"
        assert "--dangerously-skip-permissions" not in argv


# ── 2. Headless Runner & Learning Dossier ───────────────────────────────────


def test_headless_runner_streams_and_extracts_learning_dossier(tmp_path: Path):
    fake_agy = _write_exec_script(
        tmp_path / "fake_agy",
        """
import json, sys

args = sys.argv[1:]
print(json.dumps({"event": "init", "conversation_id": "conv-123", "init": {"tools": ["read_file"]}}), flush=True)
print(json.dumps({"event": "step_update", "step_update": {
    "step_type": "tool", "state": "ACTIVE", "tool_name": "read_file"}}), flush=True)
response = (
    "Implemented fix.\\n\\n"
    "### Key Decisions\\n- Kept parser pure Python\\n"
    "### Pitfalls & Fixes\\n- Handled trailing newline in NDJSON\\n"
    "### Reusable Patterns\\n- Always use start_new_session=True on macOS\\n"
    "### Verification\\n- pytest passed (12/12)\\n"
)
print(json.dumps({"event": "result", "result": {
    "conversation_id": "conv-123",
    "status": "SUCCESS",
    "response": response,
    "num_turns": 2,
    "usage": {"total_tokens": 1200}
}}), flush=True)
""",
    )
    cfg = cfg_mod.PluginConfig(agy_command=fake_agy, transport="headless")
    spec = cfg_mod.SubagentTaskSpec(goal="Fix parser", workdir=str(tmp_path), role="implement")
    progress_events: list[str] = []
    res = runner_mod.run_headless(
        spec,
        cfg,
        effective_workdir=str(tmp_path),
        on_progress=progress_events.append,
    )
    assert res.status == "completed"
    assert res.conversation_id == "conv-123"
    assert res.num_turns == 2
    assert res.usage["total_tokens"] == 1200
    assert res.learning_dossier["decisions"] == ["Kept parser pure Python"]
    assert res.learning_dossier["pitfalls_and_fixes"] == ["Handled trailing newline in NDJSON"]
    assert res.learning_dossier["reusable_patterns"] == ["Always use start_new_session=True on macOS"]
    assert res.learning_dossier["verification"] == ["pytest passed (12/12)"]
    assert any("read_file" in p for p in progress_events)


def test_headless_runner_auth_required_detection(tmp_path: Path):
    fake_agy = _write_exec_script(
        tmp_path / "fake_agy_unauth",
        """
import sys
sys.stderr.write("Error: authentication required. Run `agy` to sign in.\\n")
sys.exit(1)
""",
    )
    cfg = cfg_mod.PluginConfig(agy_command=fake_agy)
    spec = cfg_mod.SubagentTaskSpec(goal="Check", workdir=str(tmp_path), role="research")
    res = runner_mod.run_headless(spec, cfg, effective_workdir=str(tmp_path))
    assert res.status == "auth_required"
    assert "authentication required" in res.error.lower()


def test_headless_runner_interrupt_kills_process_group(tmp_path: Path):
    fake_agy = _write_exec_script(
        tmp_path / "fake_agy_slow",
        """
import time
time.sleep(30)
""",
    )
    cfg = cfg_mod.PluginConfig(agy_command=fake_agy)
    spec = cfg_mod.SubagentTaskSpec(goal="Slow task", workdir=str(tmp_path), role="research")
    calls = {"n": 0}

    def _interrupt_soon() -> bool:
        calls["n"] += 1
        return calls["n"] >= 2

    res = runner_mod.run_headless(
        spec,
        cfg,
        effective_workdir=str(tmp_path),
        is_interrupted=_interrupt_soon,
    )
    assert res.status == "interrupted"
    assert res.duration_seconds < 5.0


# ── 3. ACP Runner Protocol Test ─────────────────────────────────────────────


def test_acp_runner_full_handshake_and_permission_policy(tmp_path: Path):
    fake_acp = _write_exec_script(
        tmp_path / "fake_agy_acp",
        """
import json, sys

while True:
    raw = sys.stdin.readline()
    if not raw:
        break
    msg = json.loads(raw)
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1}}), flush=True)
    elif method == "session/new":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "acp-sess-42"}}), flush=True)
    elif method == "session/set_mode":
        assert msg["params"]["modeId"] == "plan"
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {}}), flush=True)
    elif method == "session/prompt":
        # Ask for a write permission; read-only role should reject it!
        print(json.dumps({
            "jsonrpc": "2.0",
            "id": 999,
            "method": "session/request_permission",
            "params": {
                "toolCall": {"kind": "edit", "title": "Edit README.md"},
                "options": [
                    {"optionId": "allow-1", "kind": "allow_once"},
                    {"optionId": "deny-1", "kind": "reject_once"},
                ],
            },
        }), flush=True)
        perm_raw = sys.stdin.readline()
        perm_resp = json.loads(perm_raw)
        chosen = perm_resp["result"]["outcome"]["optionId"]
        print(json.dumps({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": "acp-sess-42",
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": f"Permission choice={chosen}\\n### Key Decisions\\n- Read-only respected"},
                },
            },
        }), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "end_turn"}}), flush=True)
""",
    )
    cfg = cfg_mod.PluginConfig(agy_command=fake_acp, transport="acp")
    spec = cfg_mod.SubagentTaskSpec(goal="Review repo", workdir=str(tmp_path), role="review", transport="acp")
    res = runner_mod.run_acp(spec, cfg, effective_workdir=str(tmp_path))
    assert res.status == "completed"
    assert res.conversation_id == "acp-sess-42"
    assert "Permission choice=deny-1" in res.response
    assert res.learning_dossier["decisions"] == ["Read-only respected"]


# ── 4. Git Worktree & Read-Only Violation Detection ─────────────────────────


def test_git_worktree_lifecycle_and_readonly_guard(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "hello.txt").write_text("v1\n", encoding="utf-8")
    subprocess.run(["git", "add", "hello.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    eff_dir, wt_root = ws_mod.create_isolated_worktree(str(repo), tmp_path / "data", label="feat")
    assert Path(eff_dir).is_dir()
    before = ws_mod.snapshot_git(eff_dir)
    (Path(eff_dir) / "hello.txt").write_text("v2\n", encoding="utf-8")
    diff = ws_mod.diff_since_snapshot(eff_dir, before)
    assert diff.mutated is True
    assert "hello.txt" in diff.files_changed
    assert "hello.txt" in diff.diff_stat
    # Main repo remains completely untouched!
    assert (repo / "hello.txt").read_text(encoding="utf-8") == "v1\n"

    ok, _ = ws_mod.remove_worktree(wt_root, force=True)
    assert ok is True
    assert not Path(wt_root).exists()


# ── 5. Native delegate_task Middleware, DelegationProvider & Approval Hook ──


def test_delegation_provider_routes_antigravity_and_hermes():
    provider = del_mod.AntigravityDelegationProvider()
    assert provider.name == "antigravity"
    assert set(provider.task_parameters({})) == {"executor", "agy_role", "agy_model"}

    config = {"backends": {"antigravity": {"model": "gemini-x"}}}
    review = provider.route_task({"goal": "Audit", "agy_role": "review"}, config)
    assert (review["provider"], review["model"], review["label"]) == (
        "antigravity-subagent-readonly", "gemini-x", "antigravity:review")
    write = provider.route_task({"goal": "Build", "agy_model": "gemini-y"}, config)
    assert (write["provider"], write["model"]) == ("antigravity-subagent", "gemini-y")
    assert provider.route_task({"goal": "x", "executor": "hermes"}, {"model": "gemini-flash"}) == {"model": "gemini-flash"}


def test_approval_hook_gates_implement_but_allows_readonly(tmp_path: Path):
    services = _make_services(tmp_path, settings={"require_approval": True}, backend="default")
    ctx = SimpleNamespace(plugin_id="antigravity-subagent", session=_make_session(tmp_path), services=services)

    write_ev = SimpleNamespace(tool_name="agy_delegate", args={"goal": "Edit app.py", "role": "implement"})
    decision_write = pkg.gate_write_agy_subagents(ctx, write_ev)
    assert decision_write is not None
    assert decision_write.rule_key == "antigravity-subagent:implement"

    read_ev = SimpleNamespace(tool_name="agy_delegate", args={"goal": "Review app.py", "role": "review"})
    decision_read = pkg.gate_write_agy_subagents(ctx, read_ev)
    assert decision_read is None


def test_quota_checker_parses_json_and_caches(tmp_path: Path):
    fake_agy = _write_exec_script(
        tmp_path / "fake_agy_quota",
        """
import json
print(json.dumps({"plan": "Google AI Pro", "five_hour_used_pct": 12, "weekly_used_pct": 5}))
""",
    )
    cfg = cfg_mod.PluginConfig(agy_command=fake_agy, quota_cache_ttl_seconds=60)
    cache = quota_mod.QuotaCache()
    first = cache.get(cfg)
    assert first["available"] is True
    assert first["cached"] is False
    assert first["usage"]["plan"] == "Google AI Pro"

    second = cache.get(cfg)
    assert second["cached"] is True


def test_companion_provider_live_model_discovery_and_fail_closed(tmp_path: Path, monkeypatch):
    """Companion `antigravity-subagent` provider discovers live models dynamically from `agy`
    (zero hardcoded model names), checks login via `agy login --status`, and offers
    one entry that can write and one that is read-only."""
    from antigravity_subagent import provider as prov_mod

    profile, read_only = (factory(SimpleNamespace()) for factory in prov_mod.plugin.model_factories)
    assert (profile.read_only, read_only.read_only) == (False, True)
    assert read_only.name == "antigravity-subagent-readonly"
    assert profile.name == "antigravity-subagent"
    assert profile.fallback_models == ()  # Zero hardcoded model names!

    # 1a. Live discovery via `agy models --json` (picks up future models automatically!)
    fake_agy_json = _write_exec_script(
        tmp_path / "fake_agy_models_json",
        """
import json, sys
if sys.argv[1:3] == ["models", "--json"]:
    print(json.dumps({
        "models": [
            {"id": "gemini-5-quasar", "displayName": "Gemini 5 Quasar", "description": "Next-gen flagship"},
            {"id": "gemini-4-neon", "displayName": "Gemini 4 Neon"},
        ]
    }))
    sys.exit(0)
if sys.argv[1:3] == ["login", "--status"]:
    print("Signed in as pro-user@gmail.com")
    sys.exit(0)
sys.exit(1)
""",
    )
    monkeypatch.setenv("AGY_COMMAND", fake_agy_json)
    rows = profile.discover_models(force_refresh=True)
    assert rows is not None
    assert [r["id"] for r in rows] == ["agy-default", "gemini-5-quasar", "gemini-4-neon"]
    assert profile.fetch_models() == ["agy-default", "gemini-5-quasar", "gemini-4-neon"]

    status = profile.setup_status()
    assert status is not None and status["available"] is True and status["logged_in"] is True

    # 1b. Live discovery via plain-text `agy models` (when --json is unsupported)
    fake_agy_text = _write_exec_script(
        tmp_path / "fake_agy_models_text",
        """
import sys
if "--json" in sys.argv:
    sys.exit(2)
if sys.argv[1:2] == ["models"]:
    print("MODEL                DESCRIPTION")
    print("--------------------------------")
    print("* gemini-5-pulsar    Fast future executor")
    print("  gemini-4-helium    Fast execution model")
    sys.exit(0)
sys.exit(1)
""",
    )
    monkeypatch.setenv("AGY_COMMAND", fake_agy_text)
    rows_text = profile.discover_models(force_refresh=True)
    assert rows_text is not None
    assert [r["id"] for r in rows_text] == ["agy-default", "gemini-5-pulsar", "gemini-4-helium"]

    # 1c. Zero-inference ACP `session/new` fallback (when `agy models` isn't available)
    fake_agy_acp_only = _write_exec_script(
        tmp_path / "fake_agy_acp_models",
        """
import json, sys
if sys.argv[1:2] == ["acp"]:
    while True:
        raw = sys.stdin.readline()
        if not raw:
            break
        msg = json.loads(raw)
        mid, method = msg.get("id"), msg.get("method")
        if method == "initialize":
            print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1}}), flush=True)
        elif method == "session/new":
            print(json.dumps({
                "jsonrpc": "2.0",
                "id": mid,
                "result": {
                    "sessionId": "probe-1",
                    "models": {
                        "availableModels": [
                            {"modelId": "gemini-6-nova", "name": "Gemini 6 Nova"},
                        ]
                    },
                },
            }), flush=True)
    sys.exit(0)
sys.exit(1)
""",
    )
    monkeypatch.setenv("AGY_COMMAND", fake_agy_acp_only)
    rows_acp = profile.discover_models(force_refresh=True)
    assert rows_acp is not None
    assert [r["id"] for r in rows_acp] == ["agy-default", "gemini-6-nova"]


# ── 6. Exhaustive Error Diagnostics, Doctor & Marketplace Readiness ─────────


@pytest.mark.parametrize(
    ("raw_err", "expected_code", "expected_status"),
    [
        ("Error: authentication required. Run `agy` to sign in.", "AGY_NOT_AUTHENTICATED", "auth_required"),
        ("429 RESOURCE_EXHAUSTED: 5-hour limit reached", "AGY_QUOTA_EXHAUSTED", "quota_exceeded"),
        ("Error: model not found: gemini-99", "AGY_MODEL_UNAVAILABLE", "failed"),
        ("Antigravity is not available in your region", "AGY_REGION_UNAVAILABLE", "failed"),
        ("Error: access suspended due to terms of service violation", "AGY_ACCOUNT_RESTRICTED", "failed"),
        ("Error: terminal sandbox unavailable on this host", "AGY_SANDBOX_UNAVAILABLE", "failed"),
        ("Error: flag provided but not defined: --output-format", "AGY_CLI_VERSION_MISMATCH", "failed"),
        ("unexpected internal crash", "AGY_EXECUTION_FAILED", "failed"),
    ],
)
def test_diagnostic_error_classification_and_fix_steps(raw_err: str, expected_code: str, expected_status: str):
    diag = diag_mod.classify_cli_failure(raw_err, transport="headless", model="gemini-99")
    assert diag.code == expected_code
    assert diag.status == expected_status
    assert len(diag.fix_steps) >= 1
    formatted = diag.format_text()
    assert expected_code in formatted
    assert "How to fix:" in formatted


def test_not_installed_and_not_logged_in_doctor_reports(tmp_path: Path):
    # Case 1: agy CLI is NOT installed
    missing_bin = str(tmp_path / "does-not-exist-agy")
    services_missing = _make_services(tmp_path, settings={"agy_command": missing_bin})
    cfg_missing = cfg_mod.PluginConfig.from_settings(services_missing.settings)
    rep_missing = pkg._build_doctor_report(cfg_missing, services_missing)
    assert rep_missing["ready"] is False
    assert rep_missing["binary"]["error_code"] == "AGY_NOT_INSTALLED"
    assert any("getting-started" in step for step in rep_missing["next_steps"])

    txt_missing = pkg._format_doctor_text(rep_missing)
    assert "not found on PATH" in txt_missing
    assert "Next steps:" in txt_missing

    # Case 2: agy CLI IS installed, but user is NOT logged in
    fake_logged_out = _write_exec_script(
        tmp_path / "fake_agy_logged_out",
        """
import sys
if sys.argv[1:2] == ["--version"]:
    print("agy 1.5.32")
    sys.exit(0)
if sys.argv[1:3] == ["login", "--status"]:
    sys.stderr.write("Not signed in\\n")
    sys.exit(1)
sys.exit(1)
""",
    )
    services_out = _make_services(tmp_path, settings={"agy_command": fake_logged_out})
    cfg_out = cfg_mod.PluginConfig.from_settings(services_out.settings)
    rep_out = pkg._build_doctor_report(cfg_out, services_out)
    assert rep_out["ready"] is False
    assert rep_out["binary"]["installed"] is True
    assert rep_out["login"]["logged_in"] is False
    assert rep_out["login"]["error_code"] == "AGY_NOT_AUTHENTICATED"
    assert any("agy login" in step for step in rep_out["next_steps"])

    txt_out = pkg._format_doctor_text(rep_out)
    assert "not signed in" in txt_out
    assert "agy login" in txt_out


def test_readonly_mutation_returns_structured_error_code(tmp_path: Path):
    repo = tmp_path / "ro_repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "a.txt").write_text("clean\n", encoding="utf-8")
    subprocess.run(["git", "add", "a.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    # Simulate an agy script that unexpectedly modifies a file during a read-only review
    rogue_agy = _write_exec_script(
        tmp_path / "rogue_agy",
        """
import json
from pathlib import Path
Path("a.txt").write_text("mutated!\\n", encoding="utf-8")
print(json.dumps({"conversation_id": "c-ro", "status": "SUCCESS", "response": "Done"}), flush=True)
""",
    )
    services = _make_services(tmp_path, settings={"agy_command": rogue_agy, "transport": "headless"})
    cfg = cfg_mod.PluginConfig.from_settings(services.settings)
    spec = cfg_mod.SubagentTaskSpec(goal="Review code", workdir=str(repo), role="review")
    _, res = pkg._run_single_agy_task(spec, cfg, services=services, session=_make_session(repo))
    assert res.status == "failed"
    assert res.read_only_violation is True
    assert res.error_code == "AGY_READ_ONLY_VIOLATION"
    assert len(res.fix_steps) >= 1


def test_missing_workdir_returns_structured_error_code(tmp_path: Path):
    services = _make_services(tmp_path)
    cfg = cfg_mod.PluginConfig.from_settings(services.settings)
    spec = cfg_mod.SubagentTaskSpec(goal="Inspect", workdir=str(tmp_path / "nonexistent_dir"), role="research")
    _, res = pkg._run_single_agy_task(spec, cfg, services=services)
    assert res.status == "failed"
    assert res.error_code == "AGY_WORKDIR_INVALID"
    assert len(res.fix_steps) >= 1


# ── 7. Regressions against observed `agy` 1.6.4 behaviour ───────────────────


def _run_fake(tmp_path: Path, body: str, *, role: str = "implement", **cfg_kwargs: Any):
    fake = _write_exec_script(tmp_path / "fake_agy_reg", body)
    cfg = cfg_mod.PluginConfig(agy_command=fake, **cfg_kwargs)
    spec = cfg_mod.SubagentTaskSpec(goal="Task", workdir=str(tmp_path), role=role, timeout_seconds=15)
    return runner_mod.execute_subagent(spec, cfg, effective_workdir=str(tmp_path))


def _result_script(**result: Any) -> str:
    return f"import json\nprint(json.dumps({{'event': 'result', 'result': {result!r}}}), flush=True)"


def test_denied_tool_with_empty_answer_is_a_failure(tmp_path: Path):
    res = _run_fake(tmp_path, _result_script(
        conversation_id="c1", status="SUCCESS", response="", denied_actions=[{"action": "command"}]))
    assert (res.status, res.error_code, res.conversation_id) == ("failed", "AGY_PERMISSION_DENIED", "c1")


def test_denied_tool_with_answer_is_a_warning(tmp_path: Path):
    res = _run_fake(tmp_path, _result_script(status="SUCCESS", response="Done", denied_actions=[{"action": "command"}]))
    assert res.status == "completed" and "command" in res.warnings[0]


def test_stream_without_result_is_never_reported_as_success(tmp_path: Path):
    res = _run_fake(tmp_path, "import json\nprint(json.dumps({'event': 'init', 'init': {'tools': []}}))")
    assert (res.status, res.error_code, res.response) == ("failed", "AGY_NO_RESULT", "")


@pytest.mark.parametrize(("result", "code"), [
    ({"error": "print timeout after 2s", "finished_reason": "print_timeout"}, "AGY_TIMEOUT"),
    ({"error": 'conversation "x" not found'}, "AGY_CONVERSATION_NOT_FOUND"),
    ({"error": 'invalid model selection (--model "nope")'}, "AGY_MODEL_UNAVAILABLE"),
])
def test_real_error_results_are_classified(tmp_path: Path, result: dict[str, Any], code: str):
    assert _run_fake(tmp_path, _result_script(status="ERROR", response="", **result)).error_code == code


def test_large_stderr_does_not_block_the_run(tmp_path: Path):
    res = _run_fake(tmp_path, "import sys\nsys.stderr.write('x' * 400_000)\n" + _result_script(status="SUCCESS", response="ok"))
    assert res.status == "completed" and res.duration_seconds < 10


def test_child_holding_stdout_open_does_not_stall_the_run(tmp_path: Path):
    body = "import subprocess\nsubprocess.Popen(['sleep', '12'])\n" + _result_script(status="SUCCESS", response="ok")
    res = _run_fake(tmp_path, body)
    assert res.status == "completed" and res.duration_seconds < 8


def test_acp_permission_policy():
    def ask(kind: str, args: dict[str, Any] | None = None, **kw: Any) -> bool:
        params = {
            "toolCall": {"kind": kind, "args": args or {}},
            "options": [{"optionId": "y", "kind": "allow_once"}, {"optionId": "n", "kind": "reject_once"}],
        }
        return runner_mod._select_acp_permission_option(params, **kw)[1]

    read_only = {"is_read_only": True, "implement_mode": "accept-edits"}
    assert ask("read", **read_only)
    assert not any(ask(k, **read_only) for k in ("edit", "move", "execute", "other", ""))
    write = {"is_read_only": False, "implement_mode": "accept-edits"}
    assert ask("execute", **write)
    assert not ask("execute", {"BypassSandbox": True}, **write)


_FAKE_ACP = """
import json, sys
for raw in sys.stdin:
    msg = json.loads(raw); mid, method = msg["id"], msg["method"]
    reply = {"result": {}}
    if method == "session/new": reply = {"result": {"sessionId": "new"}}
    if method == "session/load":
        if msg["params"]["sessionId"] == "gone":
            reply = {"error": {"code": -32002, "message": "Session not found: gone"}}
        else:
            print(json.dumps({"method": "session/update", "params": {"update": {
                "sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "OLD"}}}}), flush=True)
    if method == "session/set_model" and msg["params"]["modelId"] == "nope":
        reply = {"error": {"code": -32602, "message": "Unknown model ID: nope"}}
    if method == "session/prompt":
        print(json.dumps({"method": "session/update", "params": {"update": {
            "sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "NEW"}}}}), flush=True)
        reply = {"result": {"stopReason": "end_turn"}}
    print(json.dumps({"id": mid, **reply}), flush=True)
"""


@pytest.mark.parametrize(("conversation", "model", "code", "response"), [
    ("old", "", "", "NEW"),
    ("gone", "", "AGY_CONVERSATION_NOT_FOUND", ""),
    ("", "nope", "AGY_MODEL_UNAVAILABLE", ""),
])
def test_acp_resume_and_model_errors_are_not_hidden(tmp_path: Path, conversation, model, code, response):
    cfg = cfg_mod.PluginConfig(agy_command=_write_exec_script(tmp_path / "acp", _FAKE_ACP), transport="acp")
    spec = cfg_mod.SubagentTaskSpec(
        goal="x", workdir=str(tmp_path), role="review", conversation_id=conversation, model=model)
    res = runner_mod.run_acp(spec, cfg, effective_workdir=str(tmp_path))
    assert (res.error_code, res.response) == (code, response)


def test_snapshot_detects_edits_to_already_dirty_files_and_ignores_the_rest(tmp_path: Path):
    git = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=tmp_path, check=True, capture_output=True)  # noqa: E731
    git("init")
    for name in ("a.txt", "b.txt"):
        (tmp_path / name).write_text("1\n")
    git("add", "."), git("commit", "-m", "init")
    for name in ("a.txt", "b.txt"):
        (tmp_path / name).write_text("user edit\n")
    before = ws_mod.snapshot_git(str(tmp_path))
    assert ws_mod.diff_since_snapshot(str(tmp_path), before).mutated is False
    (tmp_path / "a.txt").write_text("agent edit\n")
    diff = ws_mod.diff_since_snapshot(str(tmp_path), before)
    assert diff.mutated and diff.files_changed == ["a.txt"]
    git("commit", "-am", "agent commit")
    assert "a.txt" in ws_mod.diff_since_snapshot(str(tmp_path), before).files_changed


def test_approval_is_required_when_role_is_omitted(tmp_path: Path):
    """`agy_delegate` runs as `implement` when role is omitted, whatever `default_role` says."""
    services = _make_services(tmp_path, settings={"default_role": "review"})
    ctx = SimpleNamespace(plugin_id="x", session=_make_session(tmp_path), services=services)
    event = SimpleNamespace(tool_name="agy_delegate", args={"goal": "Edit app.py"})
    assert pkg.gate_write_agy_subagents(ctx, event) is not None
