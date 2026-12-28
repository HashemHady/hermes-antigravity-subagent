"""Runs one Hermes subagent as one `agy` session.

Hermes sees a chat client that answers in a single reply. Behind it, unmodified `agy` receives the
whole task and works through it with its own tools and its own agent loop. Hermes skills and tools reach
it as an ordinary MCP server (`bridge.py`); no tool call is ever returned to Hermes' loop, so `agy` is a
delegated agent here, not a model serving another agent's turns. Requests that do not come from a live subagent are refused.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from . import host
from .acp import AcpClosed, AcpConnection
from .bridge import INSTRUCTIONS, SERVER_NAME, ToolBridge, skill_index
from .sessions import ConversationStore

logger = logging.getLogger(__name__)

SESSION_KEY = "agy_hermes_session"
_TOOL_REQUEST = "hermes/tool"
DEFAULT_MODEL = "agy-default"
_HANDSHAKE_SECONDS = 60.0
_HEARTBEAT_SECONDS = 10.0
_SILENCE_SECONDS = 1200.0  # Hermes' own limit for a subagent stuck in one tool
_POLL_SECONDS = 0.25
_MAX_DENIAL_FOLLOW_UPS = 3
_DENIAL_SILENCE_SECONDS = 5.0

BLOCKED = (
    "[AGY_PRIMARY_LOOP_BLOCKED] Antigravity runs delegated subagents only. Google's terms allow handing agy a "
    "whole task, not using it as the model behind another agent's chat. Choose another provider for the main "
    "model in Settings > Models, and use Antigravity in Settings > Models > Subagents."
)
_READ_ONLY_NOTE = (
    "You are in read-only mode. Do not modify files. Shell commands are denied: use only your file reading and "
    "search tools. Put the complete answer in your final message, not in a separate plan or artifact file."
)
_WRITE_NOTE = (
    "You are running unattended: nobody can answer questions, so make reasonable choices and state them. A denied "
    "command will stay denied; continue without it and say what you could not verify."
)


class AgyError(RuntimeError):
    """A failed `agy` run, shaped so Hermes can classify it (see `classify`)."""

    def __init__(self, code: str, message: str, *, reason: str = "unknown", status_code: int | None = None,
                 reset_at: float | None = None) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.reason = reason
        self.status_code = status_code
        self.reset_at = reset_at

    @property
    def body(self) -> dict[str, float] | None:
        """Where Hermes looks for the time a plan limit lifts."""
        return {"resets_at": self.reset_at} if self.reset_at else None


def classify(error: Any, **_: Any) -> dict[str, Any] | None:
    """Only a rate limit is retried, in the same `agy` conversation. Any other failure is final, because the
    task may already have changed files."""
    if not isinstance(error, AgyError):
        return None
    verdict: dict[str, Any] = {"reason": error.reason, "retryable": False, "should_fallback": error.reason == "rate_limit"}
    if error.reset_at:
        verdict["error_context"] = {"reset_at": error.reset_at}
    return verdict


def _error_from(text: str, code: Any = None) -> AgyError:
    lower = text.lower()
    if code == -32000 or any(k in lower for k in ("authentication required", "not authenticated", "sign in", "not logged in")):
        return AgyError("AGY_NOT_AUTHENTICATED", f"agy is not signed in. Run `agy login`. {text}",
                        reason="auth_permanent", status_code=401)
    if any(k in lower for k in ("resource_exhausted", "quota", "code 429", "rate limit", "credits balance")):
        return AgyError("AGY_QUOTA_EXHAUSTED", text, reason="rate_limit", status_code=429)
    if any(k in lower for k in ("unknown model", "invalid model")):
        return AgyError("AGY_MODEL_UNAVAILABLE", f"{text}. Run `agy models` for the current list.",
                        reason="model_not_found", status_code=404)
    return AgyError("AGY_EXECUTION_FAILED", text or "agy failed without an error message")


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(p.get("text") or "") for p in content if isinstance(p, Mapping) and p.get("type") == "text")
    return ""


def _images_of(content: Any) -> list[dict[str, str]]:
    blocks = []
    for part in content if isinstance(content, list) else ():
        source = part.get("image_url") if isinstance(part, Mapping) else None
        url = source.get("url") if isinstance(source, Mapping) else source
        match = re.fullmatch(r"data:(image/[\w.+-]+);base64,(.+)", url, re.S) if isinstance(url, str) else None
        if match:
            blocks.append({"type": "image", "mimeType": match[1], "data": match[2]})
    return blocks


def _new_user_messages(messages: list[Any]) -> list[Mapping[str, Any]]:
    """User messages `agy` has not seen: those after the last reply."""
    fresh: list[Mapping[str, Any]] = []
    for message in reversed(messages):
        if not isinstance(message, Mapping) or message.get("role") == "assistant":
            break
        if message.get("role") == "user":
            fresh.append(message)
    return fresh[::-1]


def build_prompt(messages: list[Any], *, brief: str, cwd: str, read_only: bool, resumed: bool,
                 toolbox_note: str = "") -> list[dict[str, str]]:
    fresh = _new_user_messages(messages)
    task = "\n\n".join(t for t in (_text_of(m.get("content")).strip() for m in fresh) if t)
    images = [block for m in fresh for block in _images_of(m.get("content"))]
    if resumed:
        text = task
    else:
        # The brief names the parent's directory; an isolated child works somewhere else.
        brief = re.sub(r"(WORKSPACE PATH:\n)[^\n]*", lambda m: m[1] + cwd, brief)
        earlier = [
            f"{m['role'].title()}:\n{_text_of(m.get('content')).strip()}"
            for m in messages[: len(messages) - len(fresh)]
            if isinstance(m, Mapping) and m.get("role") in {"user", "assistant"} and _text_of(m.get("content")).strip()
        ]
        history = "EARLIER IN THIS TASK:\n" + "\n\n".join(earlier) if earlier else ""
        text = "\n\n".join(p for p in (brief, _READ_ONLY_NOTE if read_only else _WRITE_NOTE, toolbox_note, history, task) if p)
    if not task and not images:
        raise AgyError("AGY_EMPTY_TASK", "The delegated task has no text.")
    return [{"type": "text", "text": text}, *images]


def _chunk(model: str, *, content: str | None = None, reasoning: str | None = None, finish: str | None = None) -> Any:
    delta = SimpleNamespace(role="assistant", content=content, tool_calls=None, reasoning_content=reasoning, reasoning=reasoning)
    return SimpleNamespace(choices=[SimpleNamespace(index=0, delta=delta, finish_reason=finish)], model=model, usage=None)


def _usage(total: Mapping[str, int]) -> Any:
    cached = total.get("cachedReadTokens", 0)
    prompt = total.get("inputTokens", 0) + cached
    output = total.get("outputTokens", 0)
    return SimpleNamespace(
        prompt_tokens=prompt, completion_tokens=output, total_tokens=prompt + output,
        prompt_tokens_details=SimpleNamespace(cached_tokens=cached),
        completion_tokens_details=SimpleNamespace(reasoning_tokens=total.get("thoughtTokens", 0)),
    )


class _Stream:
    """Iterator Hermes can close early; closing stops `agy`."""

    def __init__(self, chunks: Iterator[Any]) -> None:
        self._chunks = chunks
        self.response = None

    def __iter__(self) -> "_Stream":
        return self

    def __next__(self) -> Any:
        return next(self._chunks)

    def close(self) -> None:
        self._chunks.close()  # type: ignore[attr-defined]


class AgySubagentClient:
    """The chat-client surface Hermes calls. One request runs one `agy` turn to completion."""

    HERMES_SKIP_TRANSPORT_WRAP = True
    HERMES_SKIP_ASYNC_WRAP = True

    def __init__(self, *, command: str, read_only: bool, data_dir: Callable[[], Path],
                 environment: Callable[[tuple[str, ...]], dict[str, str]],
                 limit_reset: Callable[[str], float | None], base_url: str = "", **_: Any) -> None:
        self.api_key = "agy-cli-login"
        self.base_url = base_url
        self.is_closed = False
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self._command = command
        self._read_only = read_only
        self._environment = environment
        self._limit_reset = limit_reset
        self._store = ConversationStore(data_dir)
        self._live: set[AcpConnection] = set()
        self._lock = threading.Lock()

    def cancel(self) -> None:
        """Stop from another thread (Stop button, /stop, `delegate_task(action='stop')`)."""
        with self._lock:
            live = tuple(self._live)
        for connection in live:
            connection.close()

    def close(self) -> None:
        self.is_closed = True
        self.cancel()

    def _create(self, **kwargs: Any) -> Any:
        extra = kwargs.get("extra_body")
        session_id = str(extra.get(SESSION_KEY) or "") if isinstance(extra, Mapping) else ""
        child = host.find_child(session_id)
        if child is None:
            raise AgyError("AGY_PRIMARY_LOOP_BLOCKED", BLOCKED.split("] ", 1)[1], reason="unknown")
        model = str(kwargs.get("model") or DEFAULT_MODEL)
        chunks = self._run(child, session_id, model, list(kwargs.get("messages") or []))
        if kwargs.get("stream"):
            return _Stream(chunks)
        text: list[str] = []
        reasoning: list[str] = []
        usage = None
        for chunk in chunks:
            usage = chunk.usage or usage
            for choice in chunk.choices:
                text.append(choice.delta.content or "")
                reasoning.append(choice.delta.reasoning_content or "")
        thoughts = "".join(reasoning) or None
        message = SimpleNamespace(role="assistant", content="".join(text), tool_calls=None, reasoning=thoughts,
                                  reasoning_content=thoughts, reasoning_details=None)
        return SimpleNamespace(choices=[SimpleNamespace(index=0, message=message, finish_reason="stop")],
                               model=model, usage=usage)

    # ── one agy turn ────────────────────────────────────────────────────────

    def _argv(self, settings: Mapping[str, Any]) -> tuple[list[str], str]:
        """`(argv, ACP mode)` from the plugin settings."""
        argv = [self._command, "acp", "--process-per-session"]
        if self._read_only:
            return argv, "plan"
        mode = str(settings.get("implement_mode") or "accept-edits").strip().lower()
        if mode == "dangerous":
            if settings.get("allow_dangerous") is not True:
                raise AgyError("AGY_DANGEROUS_MODE_DISABLED", "implement_mode 'dangerous' also needs allow_dangerous: true.")
            return [*argv, "--dangerously-skip-permissions"], ""
        if mode not in {"accept-edits", "auto", "default"}:
            mode = "accept-edits"
        sandboxed = settings.get("use_sandbox") is not False or mode == "auto"
        return ([*argv, "--sandbox"] if sandboxed else argv), mode

    def _call(self, connection: AcpConnection, method: str, params: dict[str, Any]) -> dict[str, Any]:
        """A setup request, before the task starts. Replayed history and notifications are dropped."""
        request_id = connection.request(method, params)
        deadline = time.monotonic() + _HANDSHAKE_SECONDS
        while time.monotonic() < deadline:
            message = connection.receive(_POLL_SECONDS)
            if message is None or message.get("id") != request_id or "method" in message:
                continue
            if message.get("error"):
                error = message["error"]
                raise _error_from(str(error.get("message") or error), error.get("code"))
            result = message.get("result")
            return result if isinstance(result, dict) else {}
        raise AgyError("AGY_TIMEOUT", f"agy did not answer {method} within {_HANDSHAKE_SECONDS:.0f}s.")

    def _open_session(self, connection: AcpConnection, session_id: str, cwd: str,
                      servers: list[dict[str, Any]]) -> tuple[str, bool]:
        """`(conversation, resumed)`: this subagent's own `agy` conversation when it has one."""
        self._call(connection, "initialize", {
            "protocolVersion": 1, "clientCapabilities": {},
            "clientInfo": {"name": "hermes-antigravity-subagent", "title": "Hermes Antigravity Subagent", "version": "0.3.1"},
        })
        known = self._store.get(session_id)
        if known:
            try:
                self._call(connection, "session/load", {"sessionId": known, "cwd": cwd, "mcpServers": servers})
                return known, True
            except AgyError as exc:
                if "not found" not in str(exc).lower():
                    raise
                # agy deleted it; the prompt then carries Hermes' own copy of the conversation.
        created = self._call(connection, "session/new", {"cwd": cwd, "mcpServers": servers})
        conversation = str(created.get("sessionId") or "")
        if not conversation:
            raise AgyError("AGY_EXECUTION_FAILED", "agy did not return a session.")
        self._store.put(session_id, conversation)
        return conversation, False

    def _run(self, child: host.Child, session_id: str, model: str, messages: list[Any]) -> Iterator[Any]:
        settings = host.plugin_settings()
        cwd = child.workdir()
        if not cwd:
            raise AgyError("AGY_WORKDIR_INVALID", "Hermes did not report a usable local directory for this subagent.")
        argv, mode = self._argv(settings)
        allowlist = settings.get("extra_env_allowlist")
        environment = self._environment(tuple(map(str, allowlist)) if isinstance(allowlist, (list, tuple)) else ())
        try:
            connection = AcpConnection(argv, cwd=cwd, env=environment)
        except OSError as exc:
            raise AgyError("AGY_NOT_INSTALLED", f"Could not start `{self._command}`: {exc}") from exc
        with self._lock:
            self._live.add(connection)
        bridge = None
        try:
            bridge, note = self._open_toolbox(child, settings, connection)
            servers = [bridge.config()] if bridge else []
            conversation, resumed = self._open_session(connection, session_id, cwd, servers)
            if model != DEFAULT_MODEL:
                self._call(connection, "session/set_model", {"sessionId": conversation, "modelId": model})
            if mode:
                self._call(connection, "session/set_mode", {"sessionId": conversation, "modeId": mode})
            prompt = build_prompt(messages, brief=child.brief(), cwd=cwd, read_only=self._read_only, resumed=resumed,
                                  toolbox_note=note)
            yield from self._turn(connection, child, conversation, model, prompt, cwd=cwd)
        except AcpClosed as exc:
            if connection.closed.is_set():
                raise AgyError("AGY_INTERRUPTED", "The Antigravity subagent was stopped.") from exc
            raise _error_from(str(exc)) from exc
        except AgyError as exc:
            if exc.reason == "rate_limit" and exc.reset_at is None:
                exc.reset_at = self._limit_reset(model)
            raise
        finally:
            connection.close()
            if bridge:
                bridge.close()
            with self._lock:
                self._live.discard(connection)

    def _open_toolbox(self, child: host.Child, settings: Mapping[str, Any],
                      connection: AcpConnection) -> tuple[ToolBridge | None, str]:
        """`(bridge, prompt note)` for the Hermes skills and tools this subagent may use."""
        if settings.get("hermes_tools") is False:
            return None, ""
        exclude = settings.get("hermes_tools_exclude")
        toolbox = host.Toolbox(child, read_only=self._read_only,
                               exclude=tuple(map(str, exclude)) if isinstance(exclude, (list, tuple)) else ())
        try:
            skills, catalog = toolbox.skills(), toolbox.catalog()
        except Exception:  # the task can still run on agy's own tools
            logger.warning("Hermes skills and tools are unavailable to this agy subagent", exc_info=True)
            return None, ""
        if not skills and not catalog:
            return None, ""

        def submit(work: Callable[[], Any]) -> Future:
            future: Future = Future()
            connection.post({"method": _TOOL_REQUEST, "work": work, "future": future})
            return future

        note = f"{INSTRUCTIONS}\n\nSKILLS:\n{skill_index(skills)}" if skills else INSTRUCTIONS
        return ToolBridge(toolbox, submit), note

    def _turn(self, connection: AcpConnection, child: host.Child, conversation: str, model: str,
              prompt: list[dict[str, str]], *, cwd: str) -> Iterator[Any]:
        def send(blocks: list[dict[str, str]]) -> int:
            return connection.request("session/prompt", {"sessionId": conversation, "prompt": blocks})

        waiting = {send(prompt)}
        added: dict[int, str] = {}  # messages sent into the running turn
        resend: list[str] = []
        resend_at = 0.0

        def add(message: str) -> None:
            request_id = send([{"type": "text", "text": message}])
            waiting.add(request_id)
            added[request_id] = message

        tool_lock = threading.Lock()
        totals: dict[str, int] = {}
        tools: dict[str, tuple[str, float]] = {}
        denied: list[str] = []
        text = ""
        unanswered_denials: list[str] = []
        findings: list[str] = []
        follow_ups = 0
        message_id: Any = None
        stop_reason = "end_turn"
        last_message = last_chunk = time.monotonic()

        while True:
            # agy folds a second prompt into the running turn after its current tool, like Hermes steering.
            if resend and time.monotonic() >= resend_at:
                add(resend.pop(0))
            if findings:
                note = "Hermes checked your last changes. Fix what applies, then continue:\n\n" + "\n\n".join(findings)
                findings.clear()
                add(note)
                yield _chunk(model, reasoning=f"\n[{note}]\n")
            steering = child.take_steering()
            if steering:
                add(steering)
                yield _chunk(model, reasoning=f"\n[Steered: {steering}]\n")
            elif not waiting and not resend:
                # A refused tool ends agy's turn on the spot. Hermes' subagents hear about it and carry on.
                if not unanswered_denials or follow_ups >= _MAX_DENIAL_FOLLOW_UPS or stop_reason != "end_turn":
                    break
                follow_ups += 1
                refused_now = "; ".join(unanswered_denials)
                unanswered_denials.clear()
                waiting.add(send([{"type": "text", "text": (
                    f"Denied by the user's safety rules: {refused_now}. Do not retry it or work around it. Continue "
                    "with the rest of the task, then give your final answer and say what was not done."
                )}]))

            message = connection.receive(_POLL_SECONDS)
            now = time.monotonic()
            if message is None:
                if unanswered_denials and waiting and not tools and now - last_message > _DENIAL_SILENCE_SECONDS:
                    # A denial ends agy's turn, but after a mid-turn prompt it never answers that prompt.
                    waiting.clear()
                    stop_reason = "end_turn"
                    continue
                if now - last_message > _SILENCE_SECONDS:
                    raise AgyError("AGY_TIMEOUT", f"agy sent nothing for {_SILENCE_SECONDS / 60:.0f} minutes and was stopped.")
                if now - last_chunk > _HEARTBEAT_SECONDS:
                    last_chunk = now
                    running = ", ".join(name for name, _ in tools.values())
                    child.touch(f"agy: {running}" if running else "agy is working")
                    yield _chunk(model)
                continue
            last_message = now

            method = message.get("method")
            if method == _TOOL_REQUEST:
                # Started from this thread, so the call carries the subagent's approvals and profile.
                run = host.in_child_context(lambda m=message: _settle(m["future"], m["work"], tool_lock))
                threading.Thread(target=run, name="agy-hermes-tool", daemon=True).start()
            elif method == "session/update":
                update = (message.get("params") or {}).get("update") or {}
                kind = update.get("sessionUpdate")
                content = update.get("content")
                piece = str(content.get("text") or "") if isinstance(content, Mapping) else ""
                if kind == "agent_message_chunk" and piece:
                    if text and update.get("messageId") != message_id and not text.endswith("\n\n"):
                        piece = "\n\n" + piece
                    message_id = update.get("messageId")
                    text += piece
                    unanswered_denials.clear()
                    last_chunk = now
                    yield _chunk(model, content=piece)
                elif kind == "agent_thought_chunk" and piece:
                    last_chunk = now
                    yield _chunk(model, reasoning=piece)
                elif kind in {"tool_call", "tool_call_update"}:
                    done = self._report_tool(child, update, tools, now)
                    if done and (finding := child.after_action(update, *done)):
                        findings.append(finding)
            elif method and "id" in message:
                if method != "session/request_permission":
                    connection.respond(message["id"], error={"code": -32601, "message": f"Unsupported method: {method}"})
                    continue
                params = message.get("params") or {}
                call = params.get("toolCall") or {}
                allowed = host.allow_tool(call, cwd=cwd, read_only=self._read_only, bridge=SERVER_NAME,
                                          task_id=child.subagent_id)
                blocked = child.hook_block(call) if allowed else None
                if not allowed or blocked:
                    allowed = False
                    denied.append(str(call.get("title") or call.get("name") or call.get("kind") or "tool")[:120])
                    unanswered_denials.append(f"{denied[-1]} ({blocked[:1000]})" if blocked else denied[-1])
                connection.respond(message["id"], _permission_answer(params, allowed))
                last_message = time.monotonic()  # a person may have taken a while to answer
            elif message.get("id") in waiting:
                waiting.discard(message["id"])
                if message.get("error"):
                    error = message["error"]
                    if message["id"] in added and "waiting for a permission" in str(error):
                        resend.append(added[message["id"]])  # agy takes no messages while it asks for permission
                        resend_at = now + 1.0
                        continue
                    raise _error_from(str(error.get("message") or error), error.get("code"))
                result = message.get("result") or {}
                stop_reason = str(result.get("stopReason") or "end_turn")
                for key, value in (result.get("usage") or {}).items():
                    if isinstance(value, int):
                        totals[key] = totals.get(key, 0) + value

        refused = f"Hermes denied: {'; '.join(dict.fromkeys(denied))}" if denied else ""
        if stop_reason != "end_turn" or not text.strip():
            detail = f"agy ended without an answer (stop reason: {stop_reason}). {refused}".strip()
            raise AgyError("AGY_PERMISSION_DENIED" if denied else "AGY_NO_RESULT", detail)
        if refused:
            # Structured answers must stay parseable, so there the note goes to the transcript only.
            structured = text.lstrip().startswith(("{", "[", "```"))
            yield _chunk(model, reasoning=refused) if structured else _chunk(model, content=f"\n\n({refused})")
        yield _chunk(model, finish="stop")
        yield SimpleNamespace(choices=[], model=model, usage=_usage(totals))

    @staticmethod
    def _report_tool(child: host.Child, update: Mapping[str, Any], tools: dict[str, tuple[str, float]],
                     now: float) -> tuple[str, float] | None:
        """Show the tool in Hermes. Returns `(output, seconds)` when it just succeeded."""
        call_id = str(update.get("toolCallId") or "")
        name = _display_name(update)
        status = update.get("status")
        if call_id and call_id not in tools and status not in {"completed", "failed"}:
            tools[call_id] = (name, now)
            args = update.get("args") if isinstance(update.get("args"), Mapping) else None
            child.progress("tool.started", name, str(update.get("title") or "") or None, dict(args) if args else None)
            child.touch(f"agy: {name}")
        elif status in {"completed", "failed"} and call_id in tools:
            name, started = tools.pop(call_id)
            output = "\n".join(
                str((part.get("content") or {}).get("text") or "")
                for part in update.get("content") or () if isinstance(part, Mapping) and isinstance(part.get("content"), Mapping)
            )
            child.progress("tool.completed", name, None, None, duration=round(now - started, 2),
                           is_error=status == "failed", result=output[:4000])
            return (output, now - started) if status == "completed" else None
        return None


def _settle(future: Future, work: Callable[[], Any], lock: threading.Lock) -> None:
    """Run one Hermes tool call; calls from one subagent run one at a time."""
    with lock:
        if not future.set_running_or_notify_cancel():
            return
        try:
            future.set_result(work())
        except BaseException as exc:
            future.set_exception(exc)


def _display_name(update: Mapping[str, Any]) -> str:
    """The Hermes tool or skill call behind `agy`'s generic MCP tool, else `agy`'s own tool name."""
    name = str(update.get("name") or update.get("kind") or "tool")
    args = update.get("args") if isinstance(update.get("args"), Mapping) else {}
    if name != "call_mcp_tool" or args.get("ServerName") != SERVER_NAME:
        return name
    inner = args.get("Arguments") if isinstance(args.get("Arguments"), Mapping) else {}
    tool = str(args.get("ToolName") or "hermes")
    return str(inner.get("name") or tool) if tool == "tool_call" else tool


def _permission_answer(params: Mapping[str, Any], allowed: bool) -> dict[str, Any]:
    wanted = ("allow_once",) if allowed else ("reject_once", "reject_always")
    for kind in wanted:
        for option in params.get("options") or ():
            if isinstance(option, Mapping) and option.get("kind") == kind and option.get("optionId"):
                return {"outcome": {"outcome": "selected", "optionId": option["optionId"]}}
    return {"outcome": {"outcome": "cancelled"}}
