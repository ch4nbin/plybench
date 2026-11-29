import argparse
import json
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import chess

from .chess_eval import load_tasks, verify_move
from .model_policy import ModelPolicy
from .policy import Inspection, Observation, Policy, PuzzleObservation, SCRIPTED_POLICIES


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
    tasks: list[dict[str, str]], seed: int, budget: int, policy: str | Policy, *, mate_in: int = 1
) -> dict:
    puzzles = prepare_trial(tasks, seed)
    if isinstance(policy, str):
        policy = SCRIPTED_POLICIES[policy]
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare search allocation on forced-mate puzzles.")
    parser.add_argument("--mate-in", choices=(1, 2), type=int, default=1)
    parser.add_argument("--tasks", type=Path, help="Load puzzle IDs and FEN positions from JSON.")
    parser.add_argument("--model", help="Include this model alongside the scripted policies.")
    parser.add_argument(
        "--endpoint", default="http://127.0.0.1:11434/v1/chat/completions",
        help="Chat completions URL for the model, defaulting to a local Ollama server.",
    )
    parser.add_argument("--budgets", nargs="+", type=int, default=[0, 4, 8, 16, 32])
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trace", type=Path, help="Save one JSON record per trial and policy.")
    args = parser.parse_args()
    if args.trials < 1 or min(args.budgets) < 0:
        parser.error("trial count must be positive and budgets must be nonnegative")

    tasks = load_tasks(args.mate_in, args.tasks)
    model = ModelPolicy(args.model, args.endpoint) if args.model else None

    if args.trace:
        args.trace.parent.mkdir(parents=True, exist_ok=True)
    print(f"{len(tasks)} puzzles, {args.trials} paired trials per budget")
    print("Budget  Even solve rate / calls  Adaptive solve rate / calls  Difference")
    trace = []
    for budget in args.budgets:
        seeds = range(args.seed, args.seed + args.trials)
        even = [run_trial(tasks, seed, budget, "even", mate_in=args.mate_in) for seed in seeds]
        adaptive = [run_trial(tasks, seed, budget, "adaptive", mate_in=args.mate_in) for seed in seeds]
        total_attempts = args.trials * len(tasks)
        even_rate = sum(trial["solved"] for trial in even) / total_attempts
        adaptive_rate = sum(trial["solved"] for trial in adaptive) / total_attempts
        even_calls = sum(trial["calls_used"] for trial in even) / args.trials
        adaptive_calls = sum(trial["calls_used"] for trial in adaptive) / args.trials
        difference = 100 * (adaptive_rate - even_rate)
        print(f"{budget:>6}  {even_rate:>6.1%} / {even_calls:<13.2f}"
              f"{adaptive_rate:>6.1%} / {adaptive_calls:<17.2f}{difference:+.1f} pp")
        runs = [even, adaptive]
        if model:
            model_runs = [run_trial(tasks, seed, budget, model, mate_in=args.mate_in) for seed in seeds]
            model_rate = sum(trial["solved"] for trial in model_runs) / total_attempts
            model_calls = sum(trial["calls_used"] for trial in model_runs) / args.trials
            print(f"        {model.name}: {model_rate:.1%} solved / {model_calls:.2f} calls")
            runs.append(model_runs)
        if args.trace:
            trace.extend(trial for group in zip(*runs) for trial in group)

    if args.trace:
        with args.trace.open("w", encoding="utf-8") as output:
            for trial in trace:
                output.write(json.dumps(trial) + "\n")


if __name__ == "__main__":
    main()
