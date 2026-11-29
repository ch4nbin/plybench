import json
from contextlib import redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from plybench.budget_eval import main, run_trial
from plybench.model_policy import ModelPolicy
from plybench.policy import Action


TASK = {"id": "rook-puzzle", "fen": "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1"}
BLACK_TASK = {"id": "black-rook", "fen": "r5k1/8/8/8/8/8/5PPP/6K1 b - - 0 1"}


def completion(action, move):
    content = json.dumps({"action": action, "move": move})
    return BytesIO(json.dumps({"choices": [{"message": {"content": content}}]}).encode())


class RecordingPolicy:
    name = "recording"

    def __init__(self, *actions):
        self.observations = []
        self.actions = iter(actions)

    def choose_action(self, observation):
        self.observations.append(observation)
        return next(self.actions)


class PolicyRunnerTests(unittest.TestCase):
    def test_zero_budget_still_requests_and_grades_a_submission(self):
        model = ModelPolicy("example-model", "http://127.0.0.1:11434/v1/chat/completions")
        with patch("plybench.model_policy.urlopen", return_value=completion("submit", "a1a8")) as send:
            trial = run_trial([TASK], seed=42, budget=0, policy=model)

        self.assertEqual(send.call_count, 1)
        body = json.loads(send.call_args.args[0].data)
        observation = json.loads(body["messages"][1]["content"])
        self.assertEqual(body["model"], "example-model")
        self.assertEqual(observation["calls_left"], 0)
        self.assertEqual(trial["solved"], 1)
        self.assertEqual(trial["calls_used"], 0)
        self.assertEqual(trial["episodes"][0]["submission"], "a1a8")

    def test_each_puzzle_gets_its_own_budget_and_model_submission(self):
        class Policy:
            name = "test-model"

            def choose_action(self, observation):
                self_check = "a1a8" if observation.task_id == TASK["id"] else "a8a1"
                return Action("inspect" if observation.calls_left else "submit", self_check)

        trial = run_trial([TASK, BLACK_TASK], seed=42, budget=1, policy=Policy())
        self.assertEqual(trial["solved"], 2)
        self.assertEqual(trial["calls_used"], 2)
        self.assertEqual({row["submission"] for row in trial["episodes"]}, {"a1a8", "a8a1"})

    def test_cli_requires_a_model(self):
        result = subprocess.run(
            [sys.executable, "-m", "plybench.budget_eval", "--budgets", "0"],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("required: --model", result.stderr)

    def test_cli_scores_only_requested_models_on_matched_custom_tasks(self):
        requests = []

        def model_response(request, timeout):
            requests.append(json.loads(request.data))
            return completion("submit", "a1a8")

        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.jsonl"
            tasks = Path(directory) / "tasks.json"
            tasks.write_text(json.dumps([TASK]))
            args = ["budget_eval", "--model", "one", "--model", "two", "--tasks", str(tasks),
                    "--budgets", "1", "--trials", "2", "--trace", str(trace)]
            with patch.object(sys, "argv", args), redirect_stdout(StringIO()), patch(
                "plybench.model_policy.urlopen", side_effect=model_response
            ):
                main()
            rows = [json.loads(line) for line in trace.read_text().splitlines()]

        self.assertEqual([request["model"] for request in requests], ["one", "two", "one", "two"])
        self.assertEqual(requests[0]["messages"], requests[1]["messages"])
        self.assertEqual([(row["policy"], row["seed"]) for row in rows], [
            ("model:one", 42), ("model:two", 42), ("model:one", 43), ("model:two", 43),
        ])
        self.assertTrue(all(len(row["episodes"]) == 1 and row["solved"] == 1 for row in rows))

    def test_failed_model_run_preserves_existing_trace(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.jsonl"
            prior_run = '{"existing": "completed run"}\n'
            trace.write_text(prior_run)
            args = ["budget_eval", "--model", "example", "--trace", str(trace)]
            with patch.object(sys, "argv", args), redirect_stdout(StringIO()), patch.object(
                ModelPolicy, "choose_action", side_effect=RuntimeError("model unavailable")
            ):
                with self.assertRaisesRegex(RuntimeError, "model unavailable"):
                    main()
            self.assertEqual(trace.read_text(), prior_run)

    def test_inspection_provides_evidence_and_earns_partial_credit_after_a_miss(self):
        policy = RecordingPolicy(Action("inspect", "a1a8"), Action("submit", "a1b1"))
        trial = run_trial([TASK], seed=42, budget=1, policy=policy)
        initial, followup = policy.observations
        self.assertEqual(initial.calls_left, 1)
        self.assertEqual(followup.calls_left, 0)
        self.assertEqual(followup.fen, initial.fen)
        evidence, = followup.inspections
        self.assertTrue(evidence.in_check)
        self.assertFalse(evidence.legal_replies)
        self.assertFalse(hasattr(evidence, "grade"))

        episode = trial["episodes"][0]
        self.assertEqual(episode["submission"], "a1b1")
        self.assertEqual(episode["status"], "legal_but_no_mate")
        self.assertEqual(episode["first_winning_check"], 1)
        self.assertEqual(episode["inspections"][0]["grade"], "winning_candidate")
        self.assertEqual(trial["solved"], 0)
        self.assertEqual(episode["reward_breakdown"], {"credit": 0.5, "inspection_cost": 0.02})
        self.assertEqual(trial["reward"], 0.48)

    def test_trace_separates_repeated_and_invalid_checks(self):
        policy = RecordingPolicy(Action("inspect", "a1a8"), Action("inspect", "a1a8"),
                                 Action("inspect", "a1b3"), Action("submit", "a1b1"))
        trial = run_trial([TASK], seed=42, budget=3, policy=policy)
        episode = trial["episodes"][0]
        self.assertEqual([check["grade"] for check in episode["inspections"]],
                         ["winning_candidate", "repeat", "invalid"])
        self.assertEqual(trial["reward"], 0.38)
        self.assertEqual(trial["calls_used"], 3)

    def test_two_correct_submissions_can_earn_different_rewards(self):
        efficient = RecordingPolicy(Action("inspect", "a1a8"), Action("submit", "a1a8"))
        wasteful = RecordingPolicy(Action("inspect", "a1a8"), Action("inspect", "a1a8"),
                                   Action("submit", "a1a8"))
        first = run_trial([TASK], seed=42, budget=2, policy=efficient)
        second = run_trial([TASK], seed=42, budget=2, policy=wasteful)
        self.assertEqual(first["solved"], second["solved"])
        self.assertEqual(first["reward"], 0.98)
        self.assertEqual(second["reward"], 0.93)

    def test_over_budget_action_fails_the_episode_without_running_the_tool(self):
        policy = RecordingPolicy(Action("inspect", "a1a8"), Action("submit", "a8a1"))
        trial = run_trial([TASK, BLACK_TASK], seed=1, budget=0, policy=policy)
        self.assertEqual(trial["calls_used"], 0)
        self.assertEqual(len(trial["episodes"]), 2)
        self.assertEqual(trial["episodes"][0]["status"], "budget_exceeded")
        self.assertIsNone(trial["episodes"][0]["submission"])

    def test_malformed_model_action_fails_one_puzzle_without_losing_the_batch(self):
        model = ModelPolicy("example-model", "http://127.0.0.1:11434/v1/chat/completions")
        malformed = BytesIO(b'{"choices":[{"message":{"content":"not an action"}}]}')
        with patch("plybench.model_policy.urlopen",
                   side_effect=[malformed, completion("submit", "a1a8")]):
            trial = run_trial([TASK, BLACK_TASK], seed=1, budget=0, policy=model)
        self.assertEqual([episode["status"] for episode in trial["episodes"]],
                         ["invalid_action", "solved"])

    def test_conflicting_action_fields_are_not_scored_as_a_submission(self):
        model = ModelPolicy("example-model", "http://127.0.0.1:11434/v1/chat/completions")
        content = '{"action":"inspect","action":"submit","move":"a1a8"}'
        payload = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
        with patch("plybench.model_policy.urlopen", return_value=BytesIO(payload)):
            trial = run_trial([TASK], seed=42, budget=0, policy=model)
        self.assertEqual(trial["episodes"][0]["status"], "invalid_action")
        self.assertEqual(trial["reward"], 0.0)
