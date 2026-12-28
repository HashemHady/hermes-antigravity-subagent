"""A small MCP server that lets one running `agy` subagent find and use Hermes skills and tools.

`agy` sees five fixed tools and looks up everything else when it needs it, so hundreds of Hermes tools
cost it no context. The server listens on loopback for one run only, behind a random token. It never runs
a tool itself: it hands each call to the subagent's own thread, which carries Hermes' approvals and scope.
"""

from __future__ import annotations

import hmac
import json
import logging
import re
import secrets
import threading
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

logger = logging.getLogger(__name__)

SERVER_NAME = "hermes_subagent"
_MAX_BODY_BYTES = 8 * 1024 * 1024
_MAX_RESULT_CHARS = 60_000
_MAX_MATCHES = 25

INSTRUCTIONS = (
    f"You also have Hermes' skills and tools through the MCP server `{SERVER_NAME}`. Use them on your own initiative.\n"
    "- Skills hold proven instructions for a kind of task. Before you start, load every skill below that fits with "
    "`skill_view`, and load more if the work turns out to need them.\n"
    "- For anything your own tools cannot do (connected apps, web services, media, past chats), find a tool with `tool_search`, read "
    "its parameters with `tool_describe`, and run it with `tool_call`.\n"
    "- Prefer your own tools for files, search and commands. If Hermes refuses a call, do not work around it."
)

_STRING = {"type": "string"}


def _tool(name: str, description: str, required: tuple[str, ...] = (), /, **properties: Any) -> dict[str, Any]:
    schema = {"type": "object", "properties": properties, "required": list(required)}
    return {"name": name, "description": description, "inputSchema": schema}


TOOLS = [
    _tool("skills_list", "List the available Hermes skills with a short description of each."),
    _tool("skill_view", "Load a skill's full instructions, or one of its linked files.", ("name",),
          name={**_STRING, "description": "Skill name exactly as listed."},
          file_path={**_STRING, "description": "Optional linked file inside the skill, e.g. references/api.md."}),
    _tool("tool_search", "Find Hermes tools by keywords, e.g. 'figma screenshot'. Returns names and descriptions.",
          ("query",), query=_STRING),
    _tool("tool_describe", "Get a Hermes tool's full description and parameters. Do this before the first call.",
          ("name",), name=_STRING),
    _tool("tool_call", "Run a Hermes tool found with tool_search.", ("name",),
          name=_STRING, arguments={"type": "object", "description": "Arguments matching the tool's parameters."}),
]


def rank_tools(query: str, catalog: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Catalog names matching `query`, best first. A match in the name counts most."""
    words = set(re.findall(r"[a-z0-9]+", query.lower()))
    scored = []
    for name, spec in catalog.items():
        in_name = name.lower()
        in_text = str(spec.get("description") or "").lower()
        score = sum(3 * (w in in_name) + (w in in_text) for w in words)
        if score:
            scored.append((-score, name))
    return [name for _, name in sorted(scored)[:_MAX_MATCHES]]


def _summary(text: Any, limit: int = 200) -> str:
    line = " ".join(str(text or "").split())
    return line if len(line) <= limit else line[: limit - 1] + "…"


def skill_index(skills: list[Mapping[str, Any]]) -> str:
    return "\n".join(f"- {s.get('name')}: {_summary(s.get('description'), 160)}" for s in skills)


def _content(answer: Any) -> list[dict[str, Any]]:
    """MCP content blocks for a Hermes result: plain text, or OpenAI-style text and image parts."""
    parts = answer if isinstance(answer, list) else [{"type": "text", "text": str(answer)}]
    blocks: list[dict[str, Any]] = []
    for part in parts:
        source = part.get("image_url") if isinstance(part, Mapping) else None
        url = source.get("url") if isinstance(source, Mapping) else source
        image = re.fullmatch(r"data:(image/[\w.+-]+);base64,(.+)", url, re.S) if isinstance(url, str) else None
        if image:
            blocks.append({"type": "image", "mimeType": image[1], "data": image[2]})
            continue
        text = str(part.get("text") or "") if isinstance(part, Mapping) else str(part)
        if len(text) > _MAX_RESULT_CHARS:
            text = f"{text[:_MAX_RESULT_CHARS]}\n[Cut: {len(text) - _MAX_RESULT_CHARS} more characters. Ask for less.]"
        blocks.append({"type": "text", "text": text})
    return blocks


class ToolBridge:
    """`toolbox` answers what this subagent may use; `submit` runs a function on its behalf."""

    def __init__(self, toolbox: Any, submit: Callable[[Callable[[], Any]], Future]) -> None:
        self._toolbox = toolbox
        self._submit = submit
        self._token = secrets.token_urlsafe(32)
        self._pending: set[Future] = set()
        self._lock = threading.Lock()
        self._closed = False
        bridge = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_: Any) -> None: ...

            def _reply(self, status: int, payload: Any = None) -> None:
                body = b"" if payload is None else json.dumps(payload, default=str).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                self._reply(405)

            def do_DELETE(self) -> None:
                self._reply(405)

            def do_POST(self) -> None:
                self.close_connection = True
                sent = self.headers.get("Authorization") or ""
                if not hmac.compare_digest(sent.encode("utf-8", "replace"), f"Bearer {bridge._token}".encode()):
                    return self._reply(401)
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                    if not 0 < length <= _MAX_BODY_BYTES:
                        return self._reply(413)
                    message = json.loads(self.rfile.read(length))
                except ValueError:
                    return self._reply(400)
                if not isinstance(message, dict):
                    return self._reply(400)
                if "id" not in message:
                    return self._reply(202)
                self._reply(200, {"jsonrpc": "2.0", "id": message["id"], **bridge._handle(message)})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        threading.Thread(target=self._server.serve_forever, name="agy-tool-bridge", daemon=True).start()

    def config(self) -> dict[str, Any]:
        """The ACP `mcpServers` entry for this bridge."""
        return {
            "type": "http", "name": SERVER_NAME, "url": f"http://127.0.0.1:{self._server.server_port}/mcp",
            "headers": [{"name": "Authorization", "value": f"Bearer {self._token}"}],
        }

    def close(self) -> None:
        with self._lock:
            self._closed = True
            pending = tuple(self._pending)
        for future in pending:
            future.cancel()
        self._server.shutdown()
        self._server.server_close()

    def _handle(self, message: Mapping[str, Any]) -> dict[str, Any]:
        params = message.get("params") if isinstance(message.get("params"), dict) else {}
        method = message.get("method")
        if method == "initialize":
            return {"result": {
                "protocolVersion": params.get("protocolVersion") or "2025-06-18", "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_NAME, "version": "0.3.1"},
            }}
        if method == "ping":
            return {"result": {}}
        if method == "tools/list":
            return {"result": {"tools": TOOLS}}
        if method != "tools/call":
            return {"error": {"code": -32601, "message": f"Unsupported method: {method}"}}
        arguments = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
        try:
            answer, failed = self._run(lambda: self._use(str(params.get("name") or ""), arguments)), False
        except Exception as exc:  # reported to agy, which can try something else
            logger.debug("Hermes tool bridge call failed", exc_info=True)
            answer, failed = f"{type(exc).__name__}: {exc}", True
        return {"result": {"content": _content(answer), "isError": failed}}

    def _run(self, work: Callable[[], Any]) -> Any:
        with self._lock:
            if self._closed:
                raise RuntimeError("The subagent has ended.")
            future = self._submit(work)
            self._pending.add(future)
        try:
            return future.result()
        finally:
            with self._lock:
                self._pending.discard(future)

    def _use(self, tool: str, arguments: dict[str, Any]) -> Any:
        if tool == "skills_list":
            return skill_index(self._toolbox.skills()) or "No skills are available."
        name = str(arguments.get("name") or "").strip()
        if tool == "skill_view":
            return self._toolbox.view_skill(name, str(arguments.get("file_path") or "").strip())
        catalog = self._toolbox.catalog()
        if tool == "tool_search":
            query = str(arguments.get("query") or "").strip()
            found = {name: catalog[name] for name in rank_tools(query, catalog)}
            found.update(self._toolbox.find_connectors(query))
            return "\n".join(f"- {n}: {_summary(spec.get('description'))}" for n, spec in found.items()) or "No matching tools."
        if tool not in {"tool_describe", "tool_call"}:
            raise ValueError(f"Unknown tool: {tool}")
        if tool == "tool_describe":
            return json.dumps(self._toolbox.describe(name), ensure_ascii=False, indent=1)
        given = arguments.get("arguments")
        return self._toolbox.call(name, given if isinstance(given, dict) else {})
