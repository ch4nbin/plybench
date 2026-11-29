from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class PuzzleObservation:
    task_id: str
    fen: str
    untested: tuple[str, ...]
    calls: int


@dataclass(frozen=True)
class Inspection:
    task_id: str
    move: str
    mate: bool


@dataclass(frozen=True)
class Observation:
    calls_left: int
    mate_in: int
    eligible: tuple[PuzzleObservation, ...]
    inspections: tuple[Inspection, ...]


class Policy(Protocol):
    @property
    def name(self) -> str: ...

    def choose_puzzle(self, observation: Observation) -> str: ...
