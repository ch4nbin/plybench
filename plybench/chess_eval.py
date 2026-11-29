import argparse
from dataclasses import asdict
import json
from pathlib import Path

import chess

from .policy import Inspection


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


def search_for_mate(observation: str, *, mate_in: int = 1) -> str:
    board = chess.Board(observation)
    for move in sorted(board.legal_moves, key=chess.Move.uci):
        if forces_mate(board, move, mate_in):
            return move.uci()
    raise ValueError(f"Benchmark position has no forced mate within {mate_in}: {observation}")


def parse_move(board: chess.Board, action: str) -> tuple[chess.Move | None, str]:
    try:
        move = chess.Move.from_uci(action)
    except chess.InvalidMoveError:
        return None, "malformed_move"
    if move not in board.legal_moves:
        return None, "illegal_move"
    return move, "legal"


def inspect_move(board: chess.Board, action: str) -> Inspection:
    move, status = parse_move(board, action)
    if move is None:
        return Inspection(action, status)
    child = board.copy(stack=False)
    child.push(move)
    return Inspection(action, status, child.fen(), child.is_check(),
                      tuple(sorted(reply.uci() for reply in child.legal_moves)))


def verify_move(fen: str, action: str, *, mate_in: int = 1) -> tuple[str, str]:
    board = chess.Board(fen)
    move, status = parse_move(board, action)
    if move is None:
        return status, board.fen()

    status = "solved" if forces_mate(board, move, mate_in) else "legal_but_no_mate"
    board.push(move)
    return status, board.fen()


def grade_trajectory(fen: str, inspections: list[Inspection], mate_in: int, *, solved: bool) -> dict:
    grades = []
    seen = set()
    for inspection in inspections:
        if inspection.status != "legal":
            grades.append("invalid")
        elif inspection.move in seen:
            grades.append("repeat")
        else:
            verdict, _ = verify_move(fen, inspection.move, mate_in=mate_in)
            grades.append("winning_candidate" if verdict == "solved" else "non_winning_candidate")
            seen.add(inspection.move)
    first_win = next(
        (index for index, grade in enumerate(grades, start=1) if grade == "winning_candidate"), None
    )
    # Use integer cents so the trace records exact, reproducible scores.
    credit = 100 if solved else 50 if first_win is not None else 0
    waste = grades.count("repeat") + grades.count("invalid")
    inspection_cost = min(25, 2 * len(inspections) + 3 * waste)
    return {
        "inspections": [
            {**asdict(inspection), "grade": grade}
            for inspection, grade in zip(inspections, grades, strict=True)
        ],
        "first_winning_check": first_win,
        "reward": max(0, credit - inspection_cost) / 100,
        "reward_breakdown": {"credit": credit / 100, "inspection_cost": inspection_cost / 100},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the positions in a forced-mate puzzle suite.")
    parser.add_argument("--mate-in", choices=(1, 2), type=int, default=1)
    parser.add_argument("--tasks", type=Path, help="Load puzzle IDs and FEN positions from JSON.")
    args = parser.parse_args()

    positions = load_tasks(args.mate_in, args.tasks)
    print(f"Validated {len(positions)} mate-in-{args.mate_in} puzzles.")


if __name__ == "__main__":
    main()
