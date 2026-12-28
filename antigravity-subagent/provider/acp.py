"""One `agy acp` process: newline-delimited JSON-RPC over stdio. No Hermes imports."""

from __future__ import annotations

import json
import os
import queue
import signal
import subprocess
import tempfile
import threading
from collections.abc import Mapping
from typing import Any


class AcpClosed(Exception):
    """`agy` exited, or this connection was closed, before the exchange finished."""


class AcpConnection:
    """Sends requests and yields every incoming message in order.

    `close()` is safe from any thread. Reads happen on a background thread, so the owner can keep
    polling for steering and cancellation while `agy` works.
    """

    def __init__(self, argv: list[str], *, cwd: str, env: Mapping[str, str]) -> None:
        self._stderr = tempfile.TemporaryFile()
        self._inbox: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._write_lock = threading.Lock()
        self._next_id = 0
        self.closed = threading.Event()
        kwargs: dict[str, Any] = {"start_new_session": True} if os.name != "nt" else {}
        try:
            self.process = subprocess.Popen(
                argv,
                cwd=cwd,
                env=dict(env),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._stderr,  # a file cannot fill up and block `agy`, unlike an undrained pipe
                **kwargs,
            )
        except OSError:
            self._stderr.close()
            raise
        threading.Thread(target=self._read, name="agy-acp-reader", daemon=True).start()

    def _read(self) -> None:
        assert self.process.stdout is not None
        try:
            for line in self.process.stdout:
                try:
                    message = json.loads(line)
                except ValueError:
                    continue
                if isinstance(message, dict):
                    self._inbox.put(message)
        except (OSError, ValueError):
            pass
        finally:
            self._inbox.put(None)

    def _send(self, payload: dict[str, Any]) -> None:
        assert self.process.stdin is not None
        data = (json.dumps({"jsonrpc": "2.0", **payload}) + "\n").encode("utf-8")
        try:
            with self._write_lock:
                self.process.stdin.write(data)
                self.process.stdin.flush()
        except (OSError, ValueError) as exc:
            raise AcpClosed(self.stderr_tail() or "agy stopped reading its input") from exc

    def request(self, method: str, params: dict[str, Any]) -> int:
        self._next_id += 1
        self._send({"id": self._next_id, "method": method, "params": params})
        return self._next_id

    def notify(self, method: str, params: dict[str, Any]) -> None:
        self._send({"method": method, "params": params})

    def respond(self, request_id: Any, result: Any = None, error: dict[str, Any] | None = None) -> None:
        self._send({"id": request_id, **({"error": error} if error else {"result": result})})

    def post(self, message: dict[str, Any]) -> None:
        """Wake the owner with a local message, from any thread."""
        self._inbox.put(message)

    def receive(self, timeout: float) -> dict[str, Any] | None:
        """The next message, or None after `timeout`. Raises AcpClosed at end of stream."""
        if self.closed.is_set():
            raise AcpClosed("closed")
        try:
            message = self._inbox.get(timeout=timeout)
        except queue.Empty:
            return None
        if message is None:
            self._inbox.put(None)
            raise AcpClosed(self.stderr_tail() or "agy exited before finishing")
        return message

    def stderr_tail(self) -> str:
        try:
            size = self._stderr.seek(0, os.SEEK_END)
            self._stderr.seek(max(0, size - 4000))
            return self._stderr.read().decode("utf-8", errors="replace").strip()
        except (OSError, ValueError):
            return ""

    def _signal_group(self, sig: int) -> None:
        try:
            if os.name != "nt":
                os.killpg(self.process.pid, sig)
            else:
                self.process.terminate()
        except OSError:
            pass

    def close(self, grace_seconds: float = 2.0) -> None:
        if self.closed.is_set():
            return
        self.closed.set()
        if self.process.poll() is None:
            self._signal_group(signal.SIGTERM)
            try:
                self.process.wait(timeout=grace_seconds)
            except subprocess.TimeoutExpired:
                pass
        if os.name != "nt":
            self._signal_group(signal.SIGKILL)  # children that ignored SIGTERM
        elif self.process.poll() is None:
            self.process.kill()
        try:
            self.process.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass
