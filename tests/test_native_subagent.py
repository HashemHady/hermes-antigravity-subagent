"""The native `delegate_task` child: one Hermes subagent, one `agy acp` session."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from concurrent.futures import Future
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from test_antigravity_subagent import _make_services, _write_exec_script, pkg

from antigravity_subagent.provider import client as client_mod
from antigravity_subagent.provider import host, limit_reset
from antigravity_subagent.provider.bridge import SERVER_NAME, ToolBridge
from antigravity_subagent.provider.client import SESSION_KEY, AgyError, AgySubagentClient, classify

# A scripted `agy acp` speaking the message shapes recorded from agy 1.6.4.
_FAKE_AGY = """
import json, sys
log = open(LOG, "a")
def out(o): print(json.dumps(o), flush=True)
def update(**u): out({"method": "session/update", "params": {"update": u}})
def say(text, mid="m1"): update(sessionUpdate="agent_message_chunk", content={"type": "text", "text": text}, messageId=mid)
usage = {"inputTokens": 10, "outputTokens": 5, "cachedReadTokens": 3, "thoughtTokens": 2}
log.write(json.dumps({"argv": sys.argv[1:]}) + "\\n"); log.flush()
pending = None; prompts = 0
for raw in sys.stdin:
    m = json.loads(raw); log.write(raw); log.flush()
    mid, method = m.get("id"), m.get("method")
    if method is None:
        chosen = m["result"]["outcome"].get("optionId")
        if m["id"] == 901: continue
        if chosen == "y": say("Ran it.")
        out({"id": pending, "result": {"stopReason": "end_turn", "usage": usage}}); continue
    p = m.get("params", {})
    if method == "session/new": out({"id": mid, "result": {"sessionId": "conv-1"}})
    elif method == "session/load":
        if GONE: out({"id": mid, "error": {"code": -32002, "message": "Session not found"}})
        else: say("OLD HISTORY"); out({"id": mid, "result": {}})
    elif method == "session/set_model" and p["modelId"] == "nope":
        out({"id": mid, "error": {"code": -32602, "message": "Unknown model ID: nope"}})
    elif method == "session/prompt":
        prompts += 1; text = p["prompt"][0]["text"]
        if "QUOTA" in text: out({"id": mid, "error": {"code": 429, "message": "RESOURCE_EXHAUSTED: 5-hour limit"}})
        elif "HANG" in text: pass
        elif "BUSY" in text and prompts == 2:
            out({"id": mid, "error": {"code": -32603, "message": "the running prompt is waiting for a permission or question answer"}})
        elif "SWALLOW" in text:
            out({"id": 901, "method": "session/request_permission", "params": {"toolCall": {"kind": "execute", "title": "rm", "args": {"CommandLine": "rm -rf /x"}}, "options": []}})
        elif "Denied by the user" in text: say("Finished the rest."); out({"id": mid, "result": {"stopReason": "end_turn", "usage": usage}})
        elif "COMMAND" in text:
            pending = mid
            call = {"toolCallId": "c1", "name": "run_command", "kind": "execute", "title": "rm -rf /x", "args": {"CommandLine": "rm -rf /x"}}
            update(sessionUpdate="tool_call", status="in_progress", **call)
            out({"id": 900, "method": "session/request_permission", "params": {"toolCall": call, "options": [
                {"optionId": "y", "kind": "allow_once"}, {"optionId": "a", "kind": "allow_always"}, {"optionId": "n", "kind": "reject_once"}]}})
        else:
            update(sessionUpdate="tool_call", toolCallId="r1", name="read_file", kind="read", title="File a.py", status="in_progress", args={"Path": "a.py"})
            update(sessionUpdate="tool_call_update", toolCallId="r1", name="read_file", status="completed")
            say("Looking."); say("Answer.", "m2")
            out({"id": mid, "result": {"stopReason": "end_turn", "usage": usage}})
    elif mid is not None: out({"id": mid, "result": {}})
"""


class _FakeChild:
    subagent_id = "sa-test"

    def __init__(self, cwd: Path) -> None:
        self.cwd, self.events, self.steering = cwd, [], []

    def workdir(self) -> str:
        return str(self.cwd)

    def brief(self) -> str:
        return "You are a subagent.\nWORKSPACE PATH:\n/parent/dir\nUse this path."

    def take_steering(self) -> str | None:
        return self.steering.pop(0) if self.steering else None

    def progress(self, event: str, name: str, *_: Any, **__: Any) -> None:
        self.events.append((event, name))

    def touch(self, _: str) -> None: ...

    blocked: str | None = None
    finding = ""

    def hook_block(self, _: Any) -> str | None:
        return self.blocked

    def after_action(self, *_: Any) -> str:
        found, self.finding = self.finding, ""
        return found


@pytest.fixture
def run(tmp_path: Path, monkeypatch):
    child = _FakeChild(tmp_path)
    monkeypatch.setattr(host, "find_child", lambda sid: child if sid else None)
    monkeypatch.setattr(host, "plugin_settings", lambda: {"hermes_tools": False})
    monkeypatch.setattr(host, "_command_allowed", lambda command: "rm -rf" not in command)
    log = tmp_path / "log.jsonl"

    def make(*, read_only: bool = False, gone: bool = False) -> AgySubagentClient:
        body = f"LOG = {str(log)!r}; GONE = {gone}\n" + _FAKE_AGY
        return AgySubagentClient(
            command=_write_exec_script(tmp_path / "agy", body), read_only=read_only, data_dir=lambda: tmp_path / "data",
            environment=lambda extra: {"PATH": "/usr/bin:/bin"}, limit_reset=lambda model: 1234.0)

    def ask(client: AgySubagentClient, *messages: Any, session: str = "s1", model: str = "gemini-x") -> Any:
        turns = [m if isinstance(m, dict) else {"role": "user", "content": m} for m in messages]
        return client.chat.completions.create(model=model, messages=turns, extra_body={SESSION_KEY: session} if session else {})

    def sent(method: str | None = None) -> list[dict[str, Any]]:
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        return [r for r in rows if method is None or r.get("method") == method]

    return SimpleNamespace(child=child, make=make, ask=ask, sent=sent)


def test_a_child_runs_one_agy_session_with_live_tools_and_usage(run, tmp_path: Path):
    reply = run.ask(run.make(), {"role": "system", "content": "HERMES SYSTEM PROMPT"}, "Do the task")
    message = reply.choices[0].message
    assert message.content == "Looking.\n\nAnswer." and message.tool_calls is None
    assert (reply.usage.prompt_tokens, reply.usage.completion_tokens) == (13, 5)
    assert run.child.events == [("tool.started", "read_file"), ("tool.completed", "read_file")]
    prompt = run.sent("session/prompt")[0]["params"]["prompt"][0]["text"]
    assert f"WORKSPACE PATH:\n{tmp_path}\n" in prompt and prompt.endswith("Do the task")
    assert "HERMES SYSTEM PROMPT" not in prompt
    assert run.sent()[0]["argv"] == ["acp", "--process-per-session", "--sandbox"]


def test_only_a_live_subagent_is_served(run):
    with pytest.raises(AgyError, match="AGY_PRIMARY_LOOP_BLOCKED"):
        run.ask(run.make(), "hi", session="")


def test_continue_resumes_the_same_conversation_and_sends_only_the_new_message(run):
    run.ask(run.make(), "First task")
    history = ["First task", {"role": "assistant", "content": "Answer."}, "Follow up"]
    reply = run.ask(run.make(), *history)
    assert "OLD HISTORY" not in reply.choices[0].message.content
    assert run.sent("session/load")[0]["params"]["sessionId"] == "conv-1"
    assert run.sent("session/prompt")[-1]["params"]["prompt"] == [{"type": "text", "text": "Follow up"}]


def test_continue_replays_history_when_agy_deleted_the_conversation(run):
    run.ask(run.make(), "First task")
    run.ask(run.make(gone=True), "First task", {"role": "assistant", "content": "Old answer."}, "Follow up")
    text = run.sent("session/prompt")[-1]["params"]["prompt"][0]["text"]
    assert "Old answer." in text and text.endswith("Follow up")


def test_denied_command_is_explained_and_the_task_continues(run):
    reply = run.ask(run.make(), "Run a COMMAND")
    assert "Finished the rest." in reply.choices[0].message.content
    assert "Hermes denied: rm -rf /x" in reply.choices[0].message.content
    assert len(run.sent("session/prompt")) == 2


def test_steering_is_sent_into_the_running_turn(run):
    run.child.steering.append("Change of plan")
    run.ask(run.make(), "Do the task")
    texts = [p["params"]["prompt"][0]["text"] for p in run.sent("session/prompt")]
    assert texts[-1] == "Change of plan" and len(texts) == 2


def test_plugin_hook_findings_and_blocks_reach_agy(run, monkeypatch):
    run.child.finding = "a.html:\nlow contrast"
    run.ask(run.make(), "Do the task")
    assert "low contrast" in run.sent("session/prompt")[-1]["params"]["prompt"][0]["text"]
    monkeypatch.setattr(host, "_command_allowed", lambda _: True)
    run.child.blocked = "plugin says no"
    reply = run.ask(run.make(), "Run a COMMAND", session="s9")
    assert "Hermes denied" in reply.choices[0].message.content
    assert "plugin says no" in run.sent("session/prompt")[-1]["params"]["prompt"][0]["text"]


def test_edits_reach_hooks_with_the_argument_names_of_hermes_patch(tmp_path: Path, monkeypatch):
    child = host.Child("sa-1", SimpleNamespace())
    monkeypatch.setattr(host.Child, "workdir", lambda _: str(tmp_path))
    path = str(tmp_path / "a.py")

    def seen(**args: Any) -> Any:
        return child._as_hermes_tool({"kind": "edit", "name": "edit_file", "args": {"Path": path, **args}})

    one = {"path": path, "old_string": "a", "new_string": "b"}
    assert seen(Target="a", Replacement="b") == ("patch", [one], [path])
    several = seen(Edits=[{"Target": "a", "Replacement": "b"}, {"Target": "c", "Replacement": "d"}])
    assert several == ("patch", [one, {"path": path, "old_string": "c", "new_string": "d"}], [path])
    assert "secret" in seen(NewShape="secret")[1][0]["new_string"]  # hooks still see text in a shape we do not know


def test_a_hook_can_refuse_any_one_of_several_edits(tmp_path: Path, monkeypatch):
    from agent import inline_tool_executors
    from hermes_cli import plugins

    monkeypatch.setattr(host.Child, "workdir", lambda _: str(tmp_path))
    monkeypatch.setattr(inline_tool_executors, "tool_hook_ids", lambda *_: {})
    monkeypatch.setattr(plugins, "_dispatch_pre_tool_call_hooks",
                        lambda _tool, args, **_: ("no secrets" if "KEY" in args["new_string"] else None, None))
    child = host.Child("sa-1", SimpleNamespace())
    call = {"kind": "edit", "name": "edit_file", "args": {"Path": "a.py", "Edits": [{"Target": "a", "Replacement": "b"}]}}
    assert child.hook_block(call) is None
    call["args"]["Edits"].append({"Target": "c", "Replacement": "KEY"})
    assert child.hook_block(call) == "no secrets"


def test_message_refused_during_a_permission_question_is_sent_again(run):
    run.child.steering.append("BUSY note")
    run.ask(run.make(), "Do the task")
    assert [p["params"]["prompt"][0]["text"] for p in run.sent("session/prompt")][1:] == ["BUSY note", "BUSY note"]


def test_denial_that_agy_never_answers_does_not_hang(run, monkeypatch):
    monkeypatch.setattr(client_mod, "_DENIAL_SILENCE_SECONDS", 0.5)
    assert "Finished the rest." in run.ask(run.make(), "SWALLOW").choices[0].message.content


def test_cancel_from_another_thread_kills_agy(run):
    client = run.make()
    timer = threading.Timer(1.0, client.cancel)
    timer.start()
    started = time.monotonic()
    with pytest.raises(AgyError, match="AGY_INTERRUPTED"):
        run.ask(client, "HANG")
    assert time.monotonic() - started < 6 and not client._live


def test_quota_error_carries_the_reset_time_and_nothing_is_retried(run):
    with pytest.raises(AgyError) as caught:
        run.ask(run.make(), "QUOTA")
    assert caught.value.body == {"resets_at": 1234.0}  # where Hermes reads it for auto-resume
    verdict = classify(caught.value)
    assert verdict == {"reason": "rate_limit", "retryable": False, "should_fallback": True, "error_context": {"reset_at": 1234.0}}
    with pytest.raises(AgyError, match="AGY_MODEL_UNAVAILABLE"):
        run.ask(run.make(), "x", session="s2", model="nope")
    assert classify(ValueError("other provider")) is None


def test_read_only_and_dangerous_modes(run, monkeypatch):
    run.ask(run.make(read_only=True), "Review")
    assert run.sent("session/set_mode")[-1]["params"]["modeId"] == "plan"
    monkeypatch.setattr(host, "plugin_settings", lambda: {"implement_mode": "dangerous"})
    with pytest.raises(AgyError, match="AGY_DANGEROUS_MODE_DISABLED"):
        run.ask(run.make(), "x", session="s3")


def test_permission_rules(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(host, "_command_allowed", lambda command: "rm" not in command)
    cwd = str(tmp_path)

    def ok(kind: str, read_only: bool = False, path: str = "", **args: Any) -> bool:
        call = {"kind": kind, "args": args, "locations": [{"path": path}] if path else []}
        return host.allow_tool(call, cwd=cwd, read_only=read_only)

    assert ok("read", read_only=True) and not ok("read", path=f"{cwd}/.env")
    assert not any(ok(k, read_only=True, path=f"{cwd}/a", CommandLine="ls") for k in ("edit", "execute", "delete", "other", ""))
    # Same reach as Hermes' file tools: any ordinary path, never protected ones.
    assert ok("edit", path=f"{cwd}/a.py") and ok("edit", path=f"{tmp_path.parent}/b.py")
    assert not ok("edit", path="/etc/hosts") and not ok("edit", path="~/.ssh/id_rsa") and not ok("edit", path="~/.hermes/config.yaml")
    assert not ok("edit")
    assert ok("execute", CommandLine="pytest") and not ok("execute", CommandLine="rm -rf x") and not ok("execute")
    assert ok("execute", CommandLine="npm ci", BypassSandbox=True) and not ok("execute", CommandLine="rm x", BypassSandbox=True)
    assert not ok("other")


def test_limit_reset_uses_the_exhausted_limit_of_the_right_model_family():
    groups = [
        {"name": "Gemini models", "buckets": [
            {"remaining_fraction": 0.0, "reset_time": "2027-01-01T00:00:00Z"},
            {"remaining_fraction": 0.7, "reset_time": "2027-01-05T00:00:00Z"}]},
        {"name": "Claude and GPT models", "buckets": [{"remaining_fraction": 0.9, "reset_time": "2027-02-01T00:00:00Z"}]},
    ]
    assert limit_reset("gemini-4-neon-high", groups) == 1798761600.0
    assert limit_reset("claude-x", groups) is None


@pytest.mark.parametrize(("delegation", "task", "asks"), [
    ({"backend": "antigravity"}, {}, True),
    ({"backend": "antigravity"}, {"agy_role": "review"}, False),
    ({"backend": "antigravity"}, {"executor": "hermes"}, False),
    ({"backend": "model_map"}, {"option": "coder"}, True),
    ({"backend": "model_map"}, {"option": "auditor"}, False),
    ({"backend": "model_map"}, {"option": "sonnet"}, False),
    ({"backend": "model_map", "default": "coder"}, {}, True),
    ({"provider": "antigravity-subagent"}, {}, True),
    ({}, {}, False),
])
def test_launch_approval_follows_the_route(tmp_path: Path, monkeypatch, delegation, task, asks):
    default = delegation.pop("default", None) if "default" in delegation else None
    routes = [{"name": "coder", "provider": "antigravity-subagent"}, {"name": "auditor", "provider": "antigravity-subagent-readonly"},
              {"name": "sonnet", "provider": "anthropic"}]
    section = {**delegation, "backends": {"model_map": {"options": routes, "default": default}}}
    monkeypatch.setattr(pkg, "delegation_settings", lambda: section)
    event = SimpleNamespace(tool_name="delegate_task", args={"tasks": [{"goal": "Fix it", **task}]})
    native = SimpleNamespace(services=_make_services(tmp_path))
    assert pkg.gate_write_agy_subagents(native, event) is None  # native subagents launch without asking
    ctx = SimpleNamespace(services=_make_services(tmp_path, settings={"ask_before_launch": True}))
    assert (pkg.gate_write_agy_subagents(ctx, event) is not None) is asks
    control = SimpleNamespace(tool_name="delegate_task", args={"action": "stop", "subagent_id": "x"})
    assert pkg.gate_write_agy_subagents(ctx, control) is None


def test_unreadable_settings_ask_instead_of_allowing(tmp_path: Path, monkeypatch):
    def broken() -> dict[str, Any]:
        raise OSError("unreadable")

    monkeypatch.setattr(pkg, "delegation_settings", broken)
    event = SimpleNamespace(tool_name="delegate_task", args={"goal": "x"})
    assert pkg.gate_write_agy_subagents(SimpleNamespace(services=_make_services(tmp_path, settings={"ask_before_launch": True})), event) is not None


class _FakeToolbox:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def catalog(self) -> dict[str, dict[str, Any]]:
        return {"mcp__figma__get_screenshot": {"description": "Screenshot a design"}, "web_search": {"description": "Search the web"}}

    def skills(self) -> list[dict[str, str]]:
        return [{"name": "release-notes", "description": "Use when writing release notes."}]

    def find_connectors(self, query: str) -> dict[str, Any]:
        return {}

    def describe(self, name: str) -> dict[str, Any]:
        return self.catalog()[name]

    def view_skill(self, name: str, file_path: str = "") -> str:
        return f"{name}|{file_path}"

    def call(self, name: str, arguments: dict[str, Any]) -> Any:
        if name not in self.catalog():
            raise LookupError("not available")
        self.calls.append((name, arguments))
        return [{"type": "text", "text": "x" * 70_000}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}]


@pytest.fixture
def bridge():
    def submit(work: Any) -> Future:
        future: Future = Future()
        try:
            future.set_result(work())
        except Exception as exc:
            future.set_exception(exc)
        return future

    toolbox = _FakeToolbox()
    server = ToolBridge(toolbox, submit)
    config = server.config()

    def rpc(method: str, token: str | None = None, **params: Any) -> Any:
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).encode()
        auth = config["headers"][0]["value"] if token is None else token
        request = urllib.request.Request(config["url"], data=body, headers={"Authorization": auth})
        with urllib.request.urlopen(request, timeout=5) as reply:
            return json.loads(reply.read())["result"]

    yield SimpleNamespace(toolbox=toolbox, rpc=rpc, use=lambda tool, **a: rpc("tools/call", name=tool, arguments=a))
    server.close()


def test_bridge_needs_its_token(bridge):
    with pytest.raises(urllib.error.HTTPError, match="401"):
        bridge.rpc("tools/list", token="Bearer wrong")


def test_bridge_offers_search_then_call(bridge):
    assert [t["name"] for t in bridge.rpc("tools/list")["tools"]] == [
        "skills_list", "skill_view", "tool_search", "tool_describe", "tool_call"]
    assert bridge.use("tool_search", query="figma screenshot")["content"][0]["text"] == "- mcp__figma__get_screenshot: Screenshot a design"
    assert bridge.use("skill_view", name="release-notes", file_path="references/a.md")["content"][0]["text"] == "release-notes|references/a.md"
    text, image = bridge.use("tool_call", name="web_search", arguments={"query": "q"})["content"]
    assert "[Cut: 10000 more characters" in text["text"] and image == {"type": "image", "mimeType": "image/png", "data": "QUJD"}
    assert bridge.toolbox.calls == [("web_search", {"query": "q"})]


def test_bridge_refuses_tools_outside_the_catalog(bridge):
    refused = bridge.use("tool_call", name="terminal", arguments={"command": "id"})
    assert refused["isError"] and "not available" in refused["content"][0]["text"]


def _toolbox(monkeypatch, *, read_only: bool = False, exclude: tuple[str, ...] = ()) -> host.Toolbox:
    names = ["terminal", "delegate_task", "agy_delegate", "skill_manage", "session_search", "web_search", "manage_connections",
             "mcp__cal__read", "mcp__cal__write", "skill_view"]
    toolbox = host.Toolbox(SimpleNamespace(_agent=None, subagent_id="s"), read_only=read_only, exclude=exclude)
    monkeypatch.setattr(toolbox, "_definitions", lambda: {n: {"name": n} for n in names})
    monkeypatch.setattr(host, "_reads_only", lambda n: n in {"web_search", "mcp__cal__read"})
    return toolbox


def test_toolbox_scope(monkeypatch):
    assert set(_toolbox(monkeypatch).catalog()) == {
        "skill_manage", "session_search", "web_search", "manage_connections", "mcp__cal__read", "mcp__cal__write"}
    assert set(_toolbox(monkeypatch, read_only=True).catalog()) == {"web_search", "mcp__cal__read"}
    limited = _toolbox(monkeypatch, exclude=("mcp__cal__*", "private-*"))
    assert not any(n.startswith("mcp__cal") for n in limited.catalog())
    rows = {"skills": [{"name": "private-diary"}, {"name": "notes"}, {"name": "antigravity-subagent:antigravity-subagent"}]}
    monkeypatch.setattr(limited, "_invoke", lambda name, args: json.dumps(rows))
    assert [s["name"] for s in limited.skills()] == ["notes"]
    with pytest.raises(LookupError):
        limited.view_skill("private-diary")
    with pytest.raises(LookupError):
        limited.call("terminal", {})


def test_connected_apps_are_searched_described_and_called(monkeypatch):
    spec = {"description": "Lists Gmail messages", "parameters": {"type": "object"}}

    def invoke(name: str, args: dict[str, Any]) -> str:
        if name in {"tool_search", "tool_describe"}:
            return json.dumps({"tools": {"connectors__gmail__FETCH": spec, "connectors__slack__SEND": spec, "local": spec}})
        return f"ran {name}"

    toolbox = _toolbox(monkeypatch, exclude=("connectors__slack__*",))
    monkeypatch.setattr(toolbox, "_invoke", invoke)
    assert list(toolbox.find_connectors("gmail")) == ["connectors__gmail__FETCH"]
    assert toolbox.describe("connectors__gmail__FETCH")["parameters"] == {"type": "object"}
    assert toolbox.call("connectors__gmail__FETCH", {}) == "ran connectors__gmail__FETCH"
    with pytest.raises(LookupError):
        toolbox.call("connectors__slack__SEND", {})
    read_only = _toolbox(monkeypatch, read_only=True)
    assert read_only.find_connectors("gmail") == {}
    with pytest.raises(LookupError):
        read_only.call("connectors__gmail__FETCH", {})


def test_only_our_own_mcp_server_is_allowed(tmp_path: Path):
    def ok(server: str, bridge: str = SERVER_NAME) -> bool:
        call = {"kind": "execute", "name": "call_mcp_tool", "args": {"ServerName": server, "ToolName": "x"}}
        return host.allow_tool(call, cwd=str(tmp_path), read_only=True, bridge=bridge)

    assert ok(SERVER_NAME) and not ok("something-else") and not ok("", bridge="")


HERMES_ROOT = Path(__import__("hermes_sdk").__file__).resolve().parent.parent


def test_hermes_seams_exist():
    """host.py relies on Hermes internals. If an update moves one, this fails before users do."""
    from agent.delegation_context import is_delegated_child_context
    from agent.subagents import registry
    from agent.subagents.config import _get_subagent_approval_callback
    from agent.turn_facade import detached_fork_origin
    from approval.gate import check_all_command_guards
    from hermes_cli.config import load_config_readonly
    from agent.agent_runtime_helpers import invoke_tool
    from agent.inline_tool_executors import apply_transform_tool_result, emit_terminal_post_tool_call, tool_hook_ids
    from hermes_cli.plugins import _dispatch_pre_tool_call_hooks
    from agent.file_safety import get_read_block_error, get_write_denied_error
    from agent.tool_executor import _registered_tool_worker
    from tools.builtin.files.tool import _write_precheck_error
    from tools.context import propagate_context_to_thread
    from tools.mcp.models import _store
    from tools.mcp.policy import _resolve_server_key, _tool_is_read_only
    from tools.mcp.schema import mcp_prefixed_tool_name
    from tools.schemas import get_tool_definitions
    from tools.terminal_tool import tool_session_cwd

    assert all(map(callable, (invoke_tool, apply_transform_tool_result, emit_terminal_post_tool_call,
                              tool_hook_ids, _dispatch_pre_tool_call_hooks, _registered_tool_worker, _write_precheck_error, propagate_context_to_thread,
                              get_read_block_error, get_write_denied_error,
                              _resolve_server_key, _tool_is_read_only, mcp_prefixed_tool_name, get_tool_definitions)))
    assert _store.lock and isinstance(_store.tool_server_names, dict) and isinstance(_store.tool_read_only_hints, dict)

    assert all(map(callable, (is_delegated_child_context, _get_subagent_approval_callback, detached_fork_origin,
                              check_all_command_guards, load_config_readonly, tool_session_cwd)))
    # Importing run_agent relaunches the interpreter, so its methods are checked in the source.
    source = "".join(p.read_text(encoding="utf-8") for p in HERMES_ROOT.glob("agent/*.py")) + (HERMES_ROOT / "run_agent.py").read_text(encoding="utf-8")
    assert "def _drain_pending_steer(" in source and "def _touch_activity(" in source and "ephemeral_system_prompt" in source
    assert "_turn_file_mutation_paths" in source
    assert isinstance(registry._active_subagents, dict) and registry._active_subagents_lock
    assert host.find_child("no-such-session") is None
