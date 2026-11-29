from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Action:
    kind: str
    move: str


class InvalidModelAction(ValueError):
    pass


@dataclass(frozen=True)
class Inspection:
    move: str
    status: str
    position: str | None = None
    in_check: bool | None = None
    legal_replies: tuple[str, ...] = ()


@dataclass(frozen=True)
class Observation:
    task_id: str
    fen: str
    calls_left: int
    mate_in: int
    legal_moves: tuple[str, ...]
    inspections: tuple[Inspection, ...]


class Policy(Protocol):
    @property
    def name(self) -> str: ...

    def choose_action(self, observation: Observation) -> Action: ...
