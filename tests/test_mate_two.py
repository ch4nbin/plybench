import unittest

from plybench.budget_eval import run_trial
from plybench.chess_eval import load_tasks, search_for_mate, verify_move
from plybench.policy import Action


ROOK_AND_PAWNS = "k7/2K4R/8/6p1/8/p7/8/8 w - - 0 1"
BISHOP_AND_ROOK = "k7/1R6/K2pB3/8/8/8/8/8 w - - 0 1"


class MateTwoTests(unittest.TestCase):
    def test_reference_search_solves_mate_in_two_suite(self):
        for task in load_tasks(2):
            with self.subTest(task=task["id"]):
                fen = task["fen"]
                move = search_for_mate(fen, mate_in=2)
                self.assertEqual(verify_move(fen, move, mate_in=2)[0], "solved")
                self.assertEqual(verify_move(fen, move)[0], "legal_but_no_mate")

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
        class TestPolicy:
            name = "test-policy"

            def choose_action(self, observation):
                return Action("inspect" if observation.calls_left else "submit", "h7h3")

        tasks = [{"id": "rook-and-pawns", "fen": ROOK_AND_PAWNS}]
        trial = run_trial(tasks, seed=42, budget=1, policy=TestPolicy(), mate_in=2)
        self.assertEqual(trial["solved"], 1)
        check, = trial["episodes"][0]["inspections"]
        self.assertIn("a8a7", check["legal_replies"])
        self.assertEqual(check["grade"], "winning_candidate")
        self.assertEqual(trial["mate_in"], 2)
