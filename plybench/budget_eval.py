import argparse
import json
import random
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TextIO

import chess

from .chess_eval import grade_trajectory, inspect_move, load_tasks, verify_move
from .model_policy import ModelPolicy
from .policy import Inspection, InvalidModelAction, Observation, Policy


def run_episode(task: dict[str, str], budget: int, policy: Policy, mate_in: int, rng: random.Random) -> dict:
    fen = task["fen"]
    board = chess.Board(fen)
    moves = sorted(move.uci() for move in board.legal_moves)
    rng.shuffle(moves)
    legal_moves = tuple(moves)
    inspections: list[Inspection] = []
    submission = None
    final_fen = None
    failure = None

    while True:
        observation = Observation(task["id"], fen, budget - len(inspections), mate_in,
                                  legal_moves, tuple(inspections))
        try:
            action = policy.choose_action(observation)
        except InvalidModelAction as error:
            status = "invalid_action"
            failure = str(error)
            break

        if action.kind == "submit":
            submission = action.move
            status, final_fen = verify_move(fen, submission, mate_in=mate_in)
            break
        if action.kind != "inspect":
            status = "invalid_action"
            failure = f"Unrecognized action: {action.kind}"
            break
        if not observation.calls_left:
            status = "budget_exceeded"
            failure = f"Requested an inspection of {action.move} with no calls left"
            break

        inspections.append(inspect_move(board, action.move))

    # The policy never sees these labels or the verifier's answer during the episode.
    return {
        "task_id": task["id"],
        "fen": fen,
        "legal_moves": legal_moves,
        "submission": submission,
        "final_fen": final_fen,
        "status": status,
        "failure": failure,
        **grade_trajectory(fen, inspections, mate_in, solved=status == "solved"),
    }


def run_trial(
    tasks: list[dict[str, str]], seed: int, budget: int, policy: Policy, *, mate_in: int = 1
) -> dict:
    if budget < 0:
        raise ValueError("The per-puzzle budget must be nonnegative")
    ordered_tasks = list(tasks)
    rng = random.Random(seed)
    rng.shuffle(ordered_tasks)
    episodes = [run_episode(task, budget, policy, mate_in, rng) for task in ordered_tasks]
    return {
        "schema_version": 2,
        "seed": seed,
        "mate_in": mate_in,
        "budget_per_puzzle": budget,
        "policy": policy.name,
        "solved": sum(episode["status"] == "solved" for episode in episodes),
        "calls_used": sum(len(episode["inspections"]) for episode in episodes),
        "reward": round(sum(episode["reward"] for episode in episodes), 2),
        "episodes": episodes,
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
    parser.add_argument("--budgets", nargs="+", type=int, default=[4], help="Inspection budgets per puzzle.")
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
            repeats: Counter[str] = Counter()
            invalid: Counter[str] = Counter()
            rewards: Counter[str] = Counter()
            for seed in range(args.seed, args.seed + args.trials):
                for model in models:
                    trial = run_trial(tasks, seed, budget, model, mate_in=args.mate_in)
                    solved[model.name] += trial["solved"]
                    calls[model.name] += trial["calls_used"]
                    rewards[model.name] += trial["reward"]
                    for episode in trial["episodes"]:
                        grades = Counter(check["grade"] for check in episode["inspections"])
                        repeats[model.name] += grades["repeat"]
                        invalid[model.name] += grades["invalid"]
                    if output is not None:
                        output.write(json.dumps(trial) + "\n")
            for model in models:
                rate = solved[model.name] / total_attempts
                average_calls = calls[model.name] / total_attempts
                print(f"Budget {budget} · {model.model}: {solved[model.name]}/{total_attempts} solved "
                      f"({rate:.1%}), {rewards[model.name] / total_attempts:.3f} mean reward, "
                      f"{average_calls:.2f} checks per puzzle, "
                      f"{repeats[model.name]} repeats, {invalid[model.name]} invalid checks")


if __name__ == "__main__":
    main()
