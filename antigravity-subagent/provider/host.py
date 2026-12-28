"""Every read of Hermes internals the native child needs, in one place.

The public SDK does not tell a model provider which subagent it is serving. These lookups do, and
each one fails closed: no child means no run, no working directory means no run, and an approval
that cannot be evaluated is a denial.
"""

from __future__ import annotations

import fnmatch
import json
import logging
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

PLUGIN_NAME = "antigravity-subagent"


def plugin_settings() -> Mapping[str, Any]:
    """This plugin's settings in the active profile."""
    from hermes_cli.config import load_config_readonly

    node: Any = load_config_readonly() or {}
    for key in ("plugins", "entries", PLUGIN_NAME, "settings"):
        node = node.get(key) if isinstance(node, Mapping) else None
    return node if isinstance(node, Mapping) else {}


def delegation_settings() -> Mapping[str, Any]:
    """The active profile's `delegation` section."""
    from hermes_cli.config import load_config_readonly

    section = (load_config_readonly() or {}).get("delegation")
    return section if isinstance(section, Mapping) else {}


def _as_patch(path: str, change: Any) -> dict[str, Any]:
    """One `agy` edit with the argument names of Hermes' `patch`. Hooks check these names and read the new text."""
    if isinstance(change, Mapping) and "Target" in change and "Replacement" in change:
        return {"path": path, "old_string": str(change["Target"]), "new_string": str(change["Replacement"])}
    # A shape this version does not know: show hooks all of it, so none of the new text goes unchecked.
    return {"path": path, "old_string": "", "new_string": json.dumps(change, ensure_ascii=False, default=str)}


def _as_one(changes: list[dict[str, Any]]) -> dict[str, Any]:
    """Several edits of one file as a single `patch`, for hooks that run once after the file was changed."""
    return {"path": changes[0]["path"], **{k: "\n".join(c[k] for c in changes) for k in ("old_string", "new_string")}}


class Child:
    """The live Hermes subagent a request belongs to."""

    def __init__(self, subagent_id: str, agent: Any) -> None:
        self.subagent_id = subagent_id
        self._agent = agent

    def workdir(self) -> str | None:
        """Where this child works: its own worktree when isolation is on, else the parent's directory."""
        from tools.terminal_tool import tool_session_cwd

        recorded = tool_session_cwd(self.subagent_id)
        if not recorded:
            from agent.runtime_cwd import resolve_agent_cwd

            recorded = str(resolve_agent_cwd())
        path = Path(recorded).expanduser()
        return str(path.resolve()) if path.is_dir() else None

    def brief(self) -> str:
        """The subagent instructions Hermes wrote: project context files, route instructions, how to report."""
        text = getattr(self._agent, "ephemeral_system_prompt", None)
        return text.strip() if isinstance(text, str) else ""

    def take_steering(self) -> str | None:
        drain = getattr(self._agent, "_drain_pending_steer", None)
        text = drain() if callable(drain) else None
        return text.strip() if isinstance(text, str) and text.strip() else None

    def progress(self, event: str, name: str, preview: str | None = None, args: Any = None, **extra: Any) -> None:
        """Show an `agy` tool in the Agents view and the live transcript, like a Hermes tool."""
        callback = getattr(self._agent, "tool_progress_callback", None)
        if callable(callback):
            try:
                callback(event, name, preview, args, **extra)
            except Exception:  # display only
                logger.debug("subagent progress callback failed", exc_info=True)

    def _as_hermes_tool(self, call: Mapping[str, Any]) -> tuple[str, list[dict[str, Any]], list[str]] | None:
        """`agy`'s own edit or command, the way Hermes' hooks know it: `(tool, args of each change, edited paths)`."""
        kind, args = str(call.get("kind") or "").lower(), call.get("args")
        args = args if isinstance(args, Mapping) else {}
        if kind == "execute" and args.get("CommandLine"):
            return "terminal", [{"command": str(args["CommandLine"])}], []
        path = args.get("Path") or next((loc.get("path") for loc in call.get("locations") or () if isinstance(loc, Mapping)), None)
        if kind != "edit" or not path:
            return None
        path = str(Path(self.workdir() or ".") / Path(str(path)).expanduser())
        if call.get("name") == "write_file":
            return "write_file", [{"path": path, "content": str(args.get("Content") or "")}], [path]
        changes = args.get("Edits") if isinstance(args.get("Edits"), list) and args["Edits"] else [args]
        return "patch", [_as_patch(path, change) for change in changes], [path]

    def hook_block(self, call: Mapping[str, Any]) -> str | None:
        """Why a plugin's `pre_tool_call` hook refuses this edit or command; None lets it run."""
        action = self._as_hermes_tool(call)
        if action is None:
            return None
        from agent.inline_tool_executors import tool_hook_ids
        from hermes_cli.plugins import _dispatch_pre_tool_call_hooks

        try:
            ids = tool_hook_ids(self._agent, self.subagent_id, str(call.get("toolCallId") or ""))
            for args in action[1]:
                if reason := _dispatch_pre_tool_call_hooks(action[0], args, **ids)[0]:
                    return reason
            return None
        except Exception:  # Hermes' own loop also lets a call through when a hook breaks
            logger.debug("pre_tool_call hooks failed", exc_info=True)
            return None

    def after_action(self, call: Mapping[str, Any], output: str, seconds: float) -> str:
        """Run the after-tool hooks on a finished edit or command. Returns what they want `agy` to know."""
        action = self._as_hermes_tool(call)
        if action is None:
            return ""
        from agent.inline_tool_executors import apply_transform_tool_result, emit_terminal_post_tool_call

        tool, changes, edited = action
        args = changes[0] if len(changes) == 1 else _as_one(changes)
        if edited:
            before = {"success": True, "resolved_path": edited[0], "files_modified": edited}
            paths = getattr(self._agent, "_turn_file_mutation_paths", None)
            if isinstance(paths, set):
                paths.update(edited)  # Hermes' end-of-turn checks (`pre_verify`) look here
        else:
            before = {"output": output, "exit_code": 0}
        call_info = {"function_name": tool, "function_args": args, "result": json.dumps(before, ensure_ascii=False),
                     "effective_task_id": self.subagent_id, "tool_call_id": str(call.get("toolCallId") or ""),
                     "duration_ms": int(seconds * 1000)}
        try:
            emit_terminal_post_tool_call(self._agent, **call_info)
            after = apply_transform_tool_result(self._agent, **call_info)
        except Exception:  # a broken hook must not cost the user the task
            logger.debug("after-tool hooks failed", exc_info=True)
            return ""
        if after == call_info["result"] or not isinstance(after, str):
            return ""
        try:
            added = {k: v for k, v in json.loads(after).items() if before.get(k) != v}
            text = "\n\n".join(v if isinstance(v, str) else json.dumps(v, ensure_ascii=False) for v in added.values())
        except (ValueError, AttributeError):
            text = after.removeprefix(call_info["result"]).strip()
        return f"{edited[0] if edited else args['command'][:200]}:\n{text[:8000]}" if text else ""

    def touch(self, description: str) -> None:
        touch = getattr(self._agent, "_touch_activity", None)
        if callable(touch):
            try:
                touch(description)
            except Exception:  # display only
                logger.debug("subagent activity update failed", exc_info=True)


# Everything a native subagent has reaches `agy`, except tools `agy` has its own version of, the lookup tools the
# bridge replaces, and delegation, which would let `agy` launch itself.
_NOT_FOR_AGY = frozenset({
    "terminal", "process_manage", "read_file", "write_file", "patch", "search_files",
    "skills_list", "skill_view", "tool_search", "tool_describe", "tool_call",
    "delegate_task", "agy_delegate", "agy_session", "agy_quota",
})
_CONNECTOR = "connectors__"
_READ_ONLY_TOOLS = frozenset({"web_search", "web_extract", "vision_analyze"})


def _reads_only(name: str) -> bool:
    """Built-in lookups, and MCP tools their trusted server marks read-only. Unknown means it can write."""
    if name in _READ_ONLY_TOOLS:
        return True
    from tools.mcp.models import _store
    from tools.mcp.policy import _resolve_server_key, _tool_is_read_only
    from tools.mcp.schema import mcp_prefixed_tool_name

    with _store.lock:
        server = _store.tool_server_names.get(name)
        if not server:
            return False
        raw_names = list(_store.tool_read_only_hints.get(_resolve_server_key(server), {}))
    return any(mcp_prefixed_tool_name(server, raw) == name and _tool_is_read_only(server, raw) for raw in raw_names)


class Toolbox:
    """The Hermes skills and tools one subagent may use: its own toolsets, minus what is excluded above."""

    def __init__(self, child: Child, *, read_only: bool, exclude: tuple[str, ...] = ()) -> None:
        self._child = child
        self._agent = child._agent
        self._read_only = read_only
        self._exclude = exclude
        self._catalog: dict[str, dict[str, Any]] | None = None

    def _excluded(self, name: str) -> bool:
        return any(fnmatch.fnmatchcase(name.lower(), pattern.lower()) for pattern in self._exclude)

    def _definitions(self) -> dict[str, dict[str, Any]]:
        from tools.schemas import get_tool_definitions

        rows = get_tool_definitions(
            enabled_toolsets=getattr(self._agent, "enabled_toolsets", None),
            disabled_toolsets=getattr(self._agent, "disabled_toolsets", None),
            quiet_mode=True, skip_tool_search_assembly=True,
        ) or []
        return {row["function"]["name"]: row["function"] for row in rows}

    def catalog(self) -> dict[str, dict[str, Any]]:
        if self._catalog is None:
            self._catalog = {
                name: spec for name, spec in self._definitions().items()
                if name not in _NOT_FOR_AGY and not self._excluded(name)
                and (not self._read_only or _reads_only(name))
            }
        return self._catalog

    def skills(self) -> list[dict[str, Any]]:
        if "skill_view" not in self._definitions():
            return []
        rows = json.loads(str(self._invoke("skills_list", {}))).get("skills") or []
        return [
            row for row in rows if isinstance(row, dict)
            and not str(row.get("name")).startswith(f"{PLUGIN_NAME}:") and not self._excluded(str(row.get("name") or ""))
        ]

    def view_skill(self, name: str, file_path: str = "") -> Any:
        listed = {str(row.get("name")) for row in self.skills()}
        if name not in listed:
            raise LookupError(f"No skill named '{name}'. Use skills_list.")
        return self._invoke("skill_view", {"name": name, **({"file_path": file_path} if file_path else {})})

    def _connectors(self) -> bool:
        return "manage_connections" in self.catalog()

    def find_connectors(self, query: str) -> dict[str, Any]:
        """Tools of the user's connected apps matching `query`. Hermes hosts these, so only its search sees them."""
        if not query or not self._connectors():
            return {}
        found = json.loads(str(self._invoke("tool_search", {"queries": [query]}))).get("tools") or {}
        return {n: spec for n, spec in found.items() if n.startswith(_CONNECTOR) and not self._excluded(n)}

    def describe(self, name: str) -> dict[str, Any]:
        if name in self.catalog():
            return self.catalog()[name]
        if self._usable_connector(name):
            found = json.loads(str(self._invoke("tool_describe", {"names": [name]}))).get("tools") or {}
            if name in found:
                return {"name": name, **found[name]}
        raise LookupError(f"'{name}' is not available to this subagent. Use tool_search.")

    def _usable_connector(self, name: str) -> bool:
        return name.startswith(_CONNECTOR) and self._connectors() and not self._excluded(name)

    def call(self, name: str, arguments: dict[str, Any]) -> Any:
        if name not in self.catalog() and not self._usable_connector(name):
            raise LookupError(f"'{name}' is not available to this subagent.")
        return self._invoke(name, arguments)

    def _invoke(self, name: str, arguments: dict[str, Any]) -> Any:
        """One tool call the way this subagent's own loop makes it: hooks, tool policy, trust gates, approvals."""
        from agent.agent_runtime_helpers import invoke_tool
        from agent.tool_executor import _registered_tool_worker

        with _registered_tool_worker(self._agent):  # so Stop reaches a running tool
            result = invoke_tool(self._agent, name, arguments, self._child.subagent_id, f"agy_{uuid.uuid4().hex[:16]}")
        if isinstance(result, dict) and result.get("_multimodal"):
            return result.get("content") or []
        return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)


def in_child_context(work: Callable[[], None]) -> Callable[[], None]:
    """Bind `work` to the calling subagent thread's context and approval callbacks, for use on another thread."""
    from tools.context import propagate_context_to_thread

    return propagate_context_to_thread(work)


def find_child(session_id: str) -> Child | None:
    """The running `delegate_task` child that owns `session_id`; None for anything else.

    This is what keeps `agy` out of the main chat, side questions, background reviews and helper calls.
    """
    if not session_id:
        return None
    from agent.delegation_context import is_delegated_child_context
    from agent.subagents import registry
    from agent.turn_facade import detached_fork_origin

    if not is_delegated_child_context() or detached_fork_origin():
        return None
    with registry._active_subagents_lock:
        for subagent_id, record in registry._active_subagents.items():
            agent = record.get("agent")
            if agent is not None and getattr(agent, "session_id", None) == session_id:
                return Child(subagent_id, agent)
    return None


def _command_allowed(command: str) -> bool:
    """Hermes' own command checks, with the approval behaviour its subagents use."""
    try:
        from agent.subagents.config import _get_subagent_approval_callback
        from approval.gate import check_all_command_guards

        verdict = check_all_command_guards(command, "local", approval_callback=_get_subagent_approval_callback())
    except Exception:
        logger.warning("Hermes command check failed; denying the command", exc_info=True)
        return False
    return isinstance(verdict, Mapping) and verdict.get("approved") is True


def _read_allowed(paths: list[str], cwd: str) -> bool:
    """Hermes' own read rules: no credential stores, no `.env` files."""
    from agent.file_safety import get_read_block_error

    return not any(get_read_block_error(str(Path(cwd) / Path(p).expanduser())) for p in paths)


def _write_allowed(paths: list[str], cwd: str, task_id: str) -> bool:
    """Hermes' own file-tool rules: any ordinary path, never credentials, system files or Hermes' config."""
    try:
        from agent.file_safety import get_write_denied_error
        from tools.builtin.files.tool import _write_precheck_error

        targets = [str(Path(cwd) / Path(p).expanduser()) for p in paths]
        if not targets or any(get_write_denied_error(t) for t in targets):
            return False
        return _write_precheck_error(targets, [], task_id, True) is None
    except Exception:
        logger.warning("Hermes file check failed; denying the edit", exc_info=True)
        return False


def allow_tool(call: Mapping[str, Any], *, cwd: str, read_only: bool, bridge: str = "", task_id: str = "default") -> bool:
    """Answer an `agy` permission request the way Hermes would for its own subagent."""
    kind = str(call.get("kind") or "").strip().lower()
    args: dict[str, Any] = {}
    for key in ("args", "rawInput"):
        if isinstance(call.get(key), Mapping):
            args.update(call[key])
    paths = [str(loc["path"]) for loc in call.get("locations") or () if isinstance(loc, Mapping) and loc.get("path")]
    paths += [str(v) for k, v in args.items() if k.lower().endswith("path") and isinstance(v, str) and v]

    if kind in {"read", "search", "fetch", "think"}:
        return _read_allowed(paths, cwd)
    if bridge and call.get("name") == "call_mcp_tool" and args.get("ServerName") == bridge:
        return True  # the bridge offers only what this subagent may use, and Hermes checks each call there
    if read_only:
        return False
    if kind in {"edit", "delete", "move"}:
        return _write_allowed(paths, cwd, task_id)
    if kind == "execute":
        # Also covers a request to leave agy's sandbox: native subagents have none, only this check.
        command = str(args.get("CommandLine") or args.get("command") or "").strip()
        return bool(command) and _command_allowed(command)
    return False
