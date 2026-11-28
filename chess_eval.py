import argparse
import json
import random
from collections import Counter
from pathlib import Path

import chess


POSITIONS = Path(__file__).with_name("positions.json")


def random_legal_move(observation: str, rng: random.Random) -> str:
    board = chess.Board(observation)
    moves = sorted(move.uci() for move in board.legal_moves)
    return rng.choice(moves)


def search_for_mate(observation: str) -> str:
    # The policy searches its own copy. Only the verifier applies the submitted move.
    board = chess.Board(observation)
    for move in sorted(board.legal_moves, key=chess.Move.uci):
        board.push(move)
        checkmate = board.is_checkmate()
        board.pop()
        if checkmate:
            return move.uci()
    raise ValueError(f"Benchmark position has no mate in one: {observation}")


def verify_move(fen: str, action: str) -> tuple[str, str]:
    board = chess.Board(fen)
    try:
        move = chess.Move.from_uci(action)
    except chess.InvalidMoveError:
        return "malformed_move", board.fen()
    if move not in board.legal_moves:
        return "illegal_move", board.fen()

    board.push(move)
    status = "solved" if board.is_checkmate() else "legal_but_no_mate"
    return status, board.fen()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the mate-in-one chess eval.")
    parser.add_argument("--agent", choices=("random", "search", "both"), default="both")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trace", type=Path, help="Save one JSON record per attempt.")
    args = parser.parse_args()

    positions = json.loads(POSITIONS.read_text(encoding="utf-8"))
    for task in positions:
        if not chess.Board(task["fen"]).is_valid():
            raise ValueError(f"Invalid task position: {task['id']}")

    rng = random.Random(args.seed)
    agents = {
        "random": lambda fen: random_legal_move(fen, rng),
        "search": search_for_mate,
    }
    selected = agents if args.agent == "both" else {args.agent: agents[args.agent]}
    trace = []
    for name, policy in selected.items():
        outcomes = Counter()
        for task in positions:
            fen = task["fen"]
            action = policy(fen)
            status, final_fen = verify_move(fen, action)
            outcomes[status] += 1
            trace.append({
                "task_id": task["id"],
                "agent": name,
                "seed": args.seed,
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
