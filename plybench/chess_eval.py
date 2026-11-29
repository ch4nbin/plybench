import argparse
import json
import random
from collections import Counter
from pathlib import Path

import chess


POSITIONS = Path(__file__).with_name("data") / "positions.json"
MATE_IN_TWO = POSITIONS.with_name("mate_in_two.json")


def forces_mate(board: chess.Board, move: chess.Move, mate_in: int) -> bool:
    board.push(move)
    try:
        if board.is_checkmate():
            return True
        if mate_in == 1 or board.is_game_over():
            return False

        for defense in board.legal_moves:
            board.push(defense)
            try:
                if board.is_game_over():
                    return False
                if not any(forces_mate(board, reply, mate_in - 1) for reply in board.legal_moves):
                    return False
            finally:
                board.pop()
        return True
    finally:
        board.pop()


def load_tasks(mate_in: int, path: Path | None = None) -> list[dict[str, str]]:
    path = path or {1: POSITIONS, 2: MATE_IN_TWO}[mate_in]
    tasks = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(tasks, list) or not tasks:
        raise ValueError(f"Expected a nonempty list of puzzles in {path.name}")
    seen_ids = set()
    for task in tasks:
        if not isinstance(task, dict) or any(
            not isinstance(task.get(key), str) or not task[key].strip() for key in ("id", "fen")
        ):
            raise ValueError(f"Each puzzle in {path.name} needs a nonempty id and fen")
        if task["id"] in seen_ids:
            raise ValueError(f"Duplicate puzzle ID: {task['id']}")
        seen_ids.add(task["id"])
        board = chess.Board(task["fen"])
        if not board.is_valid() or board.is_game_over():
            raise ValueError(f"Invalid or already finished task position: {task['id']}")
        if mate_in == 2 and any(forces_mate(board, move, 1) for move in board.legal_moves):
            raise ValueError(f"Mate-in-two task has an immediate mate: {task['id']}")
        search_for_mate(task["fen"], mate_in=mate_in)
    return tasks


def random_legal_move(observation: str, rng: random.Random) -> str:
    board = chess.Board(observation)
    moves = sorted(move.uci() for move in board.legal_moves)
    return rng.choice(moves)


def search_for_mate(observation: str, *, mate_in: int = 1) -> str:
    board = chess.Board(observation)
    for move in sorted(board.legal_moves, key=chess.Move.uci):
        if forces_mate(board, move, mate_in):
            return move.uci()
    raise ValueError(f"Benchmark position has no forced mate within {mate_in}: {observation}")


def verify_move(fen: str, action: str, *, mate_in: int = 1) -> tuple[str, str]:
    board = chess.Board(fen)
    try:
        move = chess.Move.from_uci(action)
    except chess.InvalidMoveError:
        return "malformed_move", board.fen()
    if move not in board.legal_moves:
        return "illegal_move", board.fen()

    status = "solved" if forces_mate(board, move, mate_in) else "legal_but_no_mate"
    board.push(move)
    return status, board.fen()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a forced-mate chess eval.")
    parser.add_argument("--agent", choices=("random", "search", "both"), default="both")
    parser.add_argument("--mate-in", choices=(1, 2), type=int, default=1)
    parser.add_argument("--tasks", type=Path, help="Load puzzle IDs and FEN positions from JSON.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trace", type=Path, help="Save one JSON record per attempt.")
    args = parser.parse_args()

    positions = load_tasks(args.mate_in, args.tasks)

    rng = random.Random(args.seed)
    agents = {
        "random": lambda fen: random_legal_move(fen, rng),
        "search": lambda fen: search_for_mate(fen, mate_in=args.mate_in),
    }
    selected = agents if args.agent == "both" else {args.agent: agents[args.agent]}
    trace = []
    for name, policy in selected.items():
        outcomes = Counter()
        for task in positions:
            fen = task["fen"]
            action = policy(fen)
            status, final_fen = verify_move(fen, action, mate_in=args.mate_in)
            outcomes[status] += 1
            trace.append({
                "task_id": task["id"],
                "agent": name,
                "seed": args.seed,
                "mate_in": args.mate_in,
                "observation": fen,
                "action": action,
                "final_fen": final_fen,
                "status": status,
            })
        solved = outcomes["solved"]
        total = len(positions)
        print(f"{name}: {solved}/{total} solved ({solved / total:.0%})")
        for status, count in sorted(outcomes.items()):
            print(f"  {status}: {count}")

    if args.trace:
        args.trace.parent.mkdir(parents=True, exist_ok=True)
        with args.trace.open("w", encoding="utf-8") as output:
            for record in trace:
                output.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
