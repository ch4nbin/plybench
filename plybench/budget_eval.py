import argparse
import json
import random
from collections import Counter, deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TextIO

import chess

from .chess_eval import load_tasks, verify_move
from .model_policy import ModelPolicy
from .policy import Inspection, Observation, Policy, PuzzleObservation


@dataclass
class PuzzleSearch:
    task_id: str
    fen: str
    untested: deque[str]
    calls: int = 0
    mate: str | None = None


def prepare_trial(tasks: list[dict[str, str]], seed: int) -> list[PuzzleSearch]:
    rng = random.Random(seed)
    puzzles = []
    for task in tasks:
        board = chess.Board(task["fen"])
        moves = sorted(move.uci() for move in board.legal_moves)
        rng.shuffle(moves)
        puzzles.append(PuzzleSearch(task["id"], task["fen"], deque(moves)))
    rng.shuffle(puzzles)
    return puzzles


def run_trial(
    tasks: list[dict[str, str]], seed: int, budget: int, policy: Policy, *, mate_in: int = 1
) -> dict:
    puzzles = prepare_trial(tasks, seed)
    inspections: list[Inspection] = []
    for call in range(budget):
        # Every task is solvable, so a sole remaining candidate needs no check.
        eligible = {
            puzzle.task_id: puzzle for puzzle in puzzles
            if puzzle.mate is None and len(puzzle.untested) > 1
        }
        if not eligible:
            break
        observation = Observation(
            calls_left=budget - call,
            mate_in=mate_in,
            eligible=tuple(
                PuzzleObservation(puzzle.task_id, puzzle.fen, tuple(puzzle.untested), puzzle.calls)
                for puzzle in eligible.values()
            ),
            inspections=tuple(inspections),
        )
        task_id = policy.choose_puzzle(observation)
        if not isinstance(task_id, str) or task_id not in eligible:
            raise ValueError(f"Policy {policy.name} chose an ineligible puzzle: {task_id!r}")
        puzzle = eligible[task_id]
        move = puzzle.untested.popleft()
        status, _ = verify_move(puzzle.fen, move, mate_in=mate_in)
        puzzle.calls += 1
        found_mate = status == "solved"
        inspections.append(Inspection(task_id, move, found_mate))
        if found_mate:
            puzzle.mate = move

    submissions = []
    for puzzle in puzzles:
        # Submit the first untested candidate when a mating move is still unknown.
        move = puzzle.mate or puzzle.untested[0]
        status, _ = verify_move(puzzle.fen, move, mate_in=mate_in)
        submissions.append({
            "task_id": puzzle.task_id,
            "action": move,
            "calls": puzzle.calls,
            "status": status,
        })
    return {
        "seed": seed,
        "mate_in": mate_in,
        "budget": budget,
        "policy": policy.name,
        "solved": sum(row["status"] == "solved" for row in submissions),
        "calls_used": len(inspections),
        "inspections": [
            {"task_id": check.task_id, "action": check.move, "mate": check.mate}
            for check in inspections
        ],
        "submissions": submissions,
    }


@contextmanager
def trace_output(path: Path | None) -> Iterator[TextIO | None]:
    if path is None:
        yield None
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        with staged.open("w", encoding="utf-8") as output:
            yield output
        staged.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate language models on forced-mate puzzles.")
    parser.add_argument("--mate-in", choices=(1, 2), type=int, default=1)
    parser.add_argument("--tasks", type=Path, help="Load puzzle IDs and FEN positions from JSON.")
    parser.add_argument("--model", action="append", required=True, help="Model ID. Repeat to compare models.")
    parser.add_argument(
        "--endpoint", default="http://127.0.0.1:11434/v1/chat/completions",
        help="Chat completions URL for the model, defaulting to a local Ollama server.",
    )
    parser.add_argument("--budgets", nargs="+", type=int, default=[4])
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trace", type=Path, help="Save one JSON record per trial and policy.")
    args = parser.parse_args()
    if args.trials < 1 or min(args.budgets) < 0:
        parser.error("trial count must be positive and budgets must be nonnegative")
    if not all(model.strip() for model in args.model) or len(set(args.model)) != len(args.model):
        parser.error("model IDs must be nonempty and unique")

    tasks = load_tasks(args.mate_in, args.tasks)
    models = [ModelPolicy(name, args.endpoint) for name in args.model]

    puzzles_label = "puzzle" if len(tasks) == 1 else "puzzles"
    trials_label = "trial" if args.trials == 1 else "trials"
    print(f"{len(tasks)} {puzzles_label}, {args.trials} {trials_label} per model and budget")
    total_attempts = args.trials * len(tasks)
    with trace_output(args.trace) as output:
        for budget in args.budgets:
            solved: Counter[str] = Counter()
            calls: Counter[str] = Counter()
            for seed in range(args.seed, args.seed + args.trials):
                for model in models:
                    trial = run_trial(tasks, seed, budget, model, mate_in=args.mate_in)
                    solved[model.name] += trial["solved"]
                    calls[model.name] += trial["calls_used"]
                    if output is not None:
                        output.write(json.dumps(trial) + "\n")
            for model in models:
                rate = solved[model.name] / total_attempts
                average_calls = calls[model.name] / args.trials
                print(f"Budget {budget} · {model.model}: {solved[model.name]}/{total_attempts} solved "
                      f"({rate:.1%}), {average_calls:.2f} calls per trial")


if __name__ == "__main__":
    main()
