"""Which `agy` conversation belongs to which Hermes subagent session, kept across restarts."""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path

_LIMIT = 500
_LOCK = threading.Lock()


class ConversationStore:
    def __init__(self, directory: Callable[[], Path]) -> None:
        self._directory = directory

    def _load(self) -> dict[str, dict[str, object]]:
        try:
            data = json.loads((self._directory() / "conversations.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def get(self, session_id: str) -> str:
        with _LOCK:
            entry = self._load().get(session_id)
        value = entry.get("conversation") if isinstance(entry, dict) else None
        return value if isinstance(value, str) else ""

    def put(self, session_id: str, conversation: str) -> None:
        with _LOCK:
            data = self._load()
            data.pop(session_id, None)
            data[session_id] = {"conversation": conversation, "at": int(time.time())}
            for old in list(data)[:-_LIMIT]:
                del data[old]
            directory = self._directory()
            directory.mkdir(parents=True, exist_ok=True)
            temporary = directory / f"conversations.{os.getpid()}.tmp"
            temporary.write_text(json.dumps(data), encoding="utf-8")
            os.replace(temporary, directory / "conversations.json")
