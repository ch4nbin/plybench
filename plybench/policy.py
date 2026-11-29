from collections.abc import Callable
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


@dataclass(frozen=True)
class ScriptedPolicy:
    name: str
    priority: Callable[[PuzzleObservation], int]

    def choose_puzzle(self, observation: Observation) -> str:
        return min(observation.eligible, key=self.priority).task_id


SCRIPTED_POLICIES = {
    "even": ScriptedPolicy("even", lambda puzzle: puzzle.calls),
    "adaptive": ScriptedPolicy("adaptive", lambda puzzle: len(puzzle.untested)),
}
