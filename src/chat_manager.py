"""Chat history management (one ChatManager per user session)."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import config


@dataclass
class ChatMessage:
    role: str  # "user" or "assistant"
    content: str
    sources: list[Any] = field(default_factory=list)  # RetrievedChunk objects
    found: bool = True  # False when the answer was not in the documents
    is_error: bool = False
    timestamp: float = field(default_factory=time.time)


class ChatManager:
    """Stores the conversation and prepares recent history for follow-up questions."""

    def __init__(self, max_history_turns: int = config.MAX_HISTORY_TURNS):
        self.max_history_turns = max_history_turns
        self._messages: list[ChatMessage] = []

    @property
    def messages(self) -> list[ChatMessage]:
        return list(self._messages)

    @property
    def is_empty(self) -> bool:
        return not self._messages

    def __len__(self) -> int:
        return len(self._messages)

    def add_user(self, content: str) -> ChatMessage:
        msg = ChatMessage(role="user", content=content)
        self._messages.append(msg)
        return msg

    def add_assistant(self, content: str, sources: list[Any] | None = None, found: bool = True) -> ChatMessage:
        msg = ChatMessage(role="assistant", content=content, sources=sources or [], found=found)
        self._messages.append(msg)
        return msg

    def add_error(self, content: str) -> ChatMessage:
        msg = ChatMessage(role="assistant", content=content, is_error=True)
        self._messages.append(msg)
        return msg

    def clear(self) -> None:
        self._messages.clear()

    def recent_history(self) -> list[dict[str, str]]:
        """Last few turns (errors excluded) as [{'role', 'content'}] for the prompt."""
        usable = [m for m in self._messages if not m.is_error]
        recent = usable[-self.max_history_turns * 2 :]
        return [{"role": m.role, "content": m.content} for m in recent]
