import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from plybench.budget_eval import run_trial
from plybench.chess_eval import verify_move


ROOK_AND_PAWNS = "k7/2K4R/8/6p1/8/p7/8/8 w - - 0 1"
BISHOP_AND_ROOK = "k7/1R6/K2pB3/8/8/8/8/8 w - - 0 1"


class MateTwoTests(unittest.TestCase):
    def test_reference_search_solves_mate_in_two_suite(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "search.jsonl"
            result = subprocess.run(
                [sys.executable, "-m", "plybench.chess_eval", "--mate-in", "2",
                 "--agent", "search", "--trace", str(trace)],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            records = [json.loads(line) for line in trace.read_text().splitlines()]
            self.assertTrue(records)
            for record in records:
                self.assertEqual(record["mate_in"], 2)
                self.assertEqual(record["status"], "solved")
                status, _ = verify_move(record["observation"], record["action"])
                self.assertEqual(status, "legal_but_no_mate")

    def test_accepts_more_than_one_forcing_first_move(self):
        for move in ("h7h3", "c7b6"):
            with self.subTest(move=move):
                status, _ = verify_move(ROOK_AND_PAWNS, move, mate_in=2)
                self.assertEqual(status, "solved")

    def test_one_defense_is_enough_to_refute_a_move(self):
        # ...Ka7 refutes Rh6 even though either pawn advance allows Ra6#.
        status, _ = verify_move(ROOK_AND_PAWNS, "h7h6", mate_in=2)
        self.assertEqual(status, "legal_but_no_mate")

    def test_stalemate_is_not_a_forced_mate(self):
        status, _ = verify_move(BISHOP_AND_ROOK, "e6d5", mate_in=2)
        self.assertEqual(status, "legal_but_no_mate")

    def test_defense_can_end_game_with_automatic_draw(self):
        fen = "k7/8/8/2K4Q/8/8/8/8 w - - 148 1"
        status, _ = verify_move(fen, "c5b6", mate_in=2)
        self.assertEqual(status, "legal_but_no_mate")

    def test_budget_trial_uses_the_mate_in_two_goal_for_checks_and_grades(self):
        tasks = [{"id": "rook-and-pawns", "fen": ROOK_AND_PAWNS}]
        trial = run_trial(tasks, seed=42, budget=100, policy="even", mate_in=2)
        self.assertEqual(trial["solved"], 1)
        self.assertTrue(any(call["mate"] for call in trial["inspections"]))
        self.assertEqual(trial["mate_in"], 2)
