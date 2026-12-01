"""Shared infrastructure of the agents: messages, blackboard and compute budget."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from e2e_phy.config import to_plain
from e2e_phy.mlops.environment import utc_now
from e2e_phy.results import write_json

Log = Callable[[str], None]


@dataclass(frozen=True)
class Message:
    seq: int
    time_utc: str
    sender: str
    kind: str
    content: dict[str, Any] = field(default_factory=dict)


class Blackboard:
    """Append-only log of what every agent did and found. It is the campaign's audit trail."""

    def __init__(self) -> None:
        self.messages: list[Message] = []

    def post(self, sender: str, kind: str, **content: Any) -> Message:
        message = Message(len(self.messages), utc_now(), sender, kind, to_plain(content))
        self.messages.append(message)
        return message

    def of_kind(self, kind: str) -> list[Message]:
        return [message for message in self.messages if message.kind == kind]

    def to_dict(self) -> dict[str, Any]:
        return {"messages": [asdict(message) for message in self.messages]}

    def save(self, path: str | Path) -> Path:
        return write_json(path, self.to_dict())


class BudgetExceeded(RuntimeError):
    """Raised when more training steps are charged than the budget allows."""


@dataclass
class Budget:
    """Training budget in gradient steps, the dominant cost of a campaign."""

    training_steps: int
    used_steps: int = 0

    @property
    def remaining(self) -> int:
        return self.training_steps - self.used_steps

    def affordable_epochs(self, steps_per_epoch: int, wanted: int) -> int:
        """Largest number of whole epochs, at most ``wanted``, that still fits the budget."""
        return max(0, min(wanted, self.remaining // steps_per_epoch))

    def charge(self, steps: int) -> None:
        if steps > self.remaining:
            raise BudgetExceeded(f"{steps} steps requested, {self.remaining} remaining")
        self.used_steps += steps


class Agent:
    """An agent has a role name and reports its work to the blackboard."""

    name = "agent"

    def __init__(self, blackboard: Blackboard, log: Log | None = None) -> None:
        self.blackboard = blackboard
        self._log = log

    def say(self, kind: str, text: str, **content: Any) -> Message:
        if self._log is not None:
            self._log(f"[{self.name}] {text}")
        return self.blackboard.post(self.name, kind, text=text, **content)
