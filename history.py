"""Simple JSON-based conversation history."""

import json
import os
from pathlib import Path


class ConversationHistory:
    def __init__(self, history_dir: Path, max_messages: int = 40):
        history_dir.mkdir(parents=True, exist_ok=True)
        self.path = history_dir / "conversation.json"
        self.max_messages = max_messages
        self.messages = self._load()

    def _load(self) -> list[dict]:
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, list):
                return []
            return [
                {"role": item["role"], "content": item["content"]}
                for item in data
                if isinstance(item, dict)
                and item.get("role") in {"user", "assistant", "system"}
                and isinstance(item.get("content"), str)
            ][-self.max_messages :]
        except (json.JSONDecodeError, OSError):
            return []

    def add(self, role: str, content: str) -> None:
        if role not in {"user", "assistant", "system"}:
            raise ValueError("Invalid history role")
        self.messages.append({"role": role, "content": content})
        self.messages = self.messages[-self.max_messages :]
        self.save()

    def add_exchange(self, question: str, answer: str) -> None:
        self.messages.append({"role": "user", "content": question})
        self.messages.append({"role": "assistant", "content": answer})
        self.messages = self.messages[-self.max_messages :]
        self.save()

    def save(self) -> None:
        temporary_path = self.path.with_suffix(".json.tmp")
        temporary_path.write_text(
            json.dumps(self.messages, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(temporary_path, self.path)

    def clear(self) -> None:
        self.messages = []
        if self.path.exists():
            self.path.unlink()
