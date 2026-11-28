import argparse
import json
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import chess

from chess_eval import POSITIONS, search_for_mate, verify_move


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


def run_trial(tasks: list[dict[str, str]], seed: int, budget: int, policy: str) -> dict:
    puzzles = prepare_trial(tasks, seed)
    priority = {
        "even": lambda puzzle: puzzle.calls,
        "adaptive": lambda puzzle: len(puzzle.untested),
    }[policy]
    inspections = []
    for _ in range(budget):
        # A sole remaining candidate must solve a guaranteed mate-in-one task.
        eligible = [puzzle for puzzle in puzzles if puzzle.mate is None and len(puzzle.untested) > 1]
        if not eligible:
            break
        puzzle = min(eligible, key=priority)
        move = puzzle.untested.popleft()
        status, _ = verify_move(puzzle.fen, move)
        puzzle.calls += 1
        found_mate = status == "solved"
        inspections.append({"task_id": puzzle.task_id, "action": move, "mate": found_mate})
        if found_mate:
            puzzle.mate = move

    submissions = []
    for puzzle in puzzles:
        # Submit the first untested candidate when a mating move is still unknown.
        move = puzzle.mate or puzzle.untested[0]
        status, _ = verify_move(puzzle.fen, move)
        submissions.append({
            "task_id": puzzle.task_id,
            "action": move,
            "calls": puzzle.calls,
            "status": status,
        })
    return {
        "seed": seed,
        "budget": budget,
        "policy": policy,
        "solved": sum(row["status"] == "solved" for row in submissions),
        "calls_used": len(inspections),
        "inspections": inspections,
        "submissions": submissions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare search allocation on mate-in-one puzzles.")
    parser.add_argument("--budgets", nargs="+", type=int, default=[0, 4, 8, 16, 32])
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trace", type=Path, help="Save one JSON record per trial and policy.")
    args = parser.parse_args()
    if args.trials < 1 or min(args.budgets) < 0:
        parser.error("trial count must be positive and budgets must be nonnegative")

    tasks = json.loads(POSITIONS.read_text(encoding="utf-8"))
    for task in tasks:
        if not chess.Board(task["fen"]).is_valid():
            raise ValueError(f"Invalid task position: {task['id']}")
        search_for_mate(task["fen"])

    if args.trace:
        args.trace.parent.mkdir(parents=True, exist_ok=True)
    print(f"{len(tasks)} puzzles, {args.trials} paired trials per budget")
    print("Budget  Even solve rate / calls  Adaptive solve rate / calls  Difference")
    trace = []
    for budget in args.budgets:
        even = [run_trial(tasks, seed, budget, "even") for seed in range(args.seed, args.seed + args.trials)]
        adaptive = [run_trial(tasks, seed, budget, "adaptive") for seed in range(args.seed, args.seed + args.trials)]
        total_attempts = args.trials * len(tasks)
        even_rate = sum(trial["solved"] for trial in even) / total_attempts
        adaptive_rate = sum(trial["solved"] for trial in adaptive) / total_attempts
        even_calls = sum(trial["calls_used"] for trial in even) / args.trials
        adaptive_calls = sum(trial["calls_used"] for trial in adaptive) / args.trials
        difference = 100 * (adaptive_rate - even_rate)
        print(f"{budget:>6}  {even_rate:>6.1%} / {even_calls:<13.2f}"
              f"{adaptive_rate:>6.1%} / {adaptive_calls:<17.2f}{difference:+.1f} pp")
        if args.trace:
            trace.extend(trial for pair in zip(even, adaptive) for trial in pair)

    if args.trace:
        with args.trace.open("w", encoding="utf-8") as output:
            for trial in trace:
                output.write(json.dumps(trial) + "\n")


if __name__ == "__main__":
    main()
