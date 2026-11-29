import json
from io import BytesIO
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from plybench.budget_eval import run_trial
from plybench.model_policy import ModelPolicy


TASK = {"id": "rook-puzzle", "fen": "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1"}


class RecordingPolicy:
    name = "recording"

    def __init__(self):
        self.observations = []

    def choose_puzzle(self, observation):
        self.observations.append(observation)
        return observation.eligible[0].task_id


class PolicyRunnerTests(unittest.TestCase):
    def test_custom_task_file_is_used_by_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            tasks = Path(directory) / "tasks.json"
            tasks.write_text(json.dumps([TASK]))
            result = subprocess.run(
                [sys.executable, "-m", "plybench.budget_eval", "--tasks", str(tasks),
                 "--budgets", "0", "--trials", "1"], capture_output=True, text=True,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("1 puzzle", result.stdout)

    def test_harness_gives_a_swappable_policy_budget_and_feedback(self):
        policy = RecordingPolicy()
        trial = run_trial([TASK], seed=42, budget=2, policy=policy)
        first, second = policy.observations
        self.assertEqual(trial["policy"], "recording")
        self.assertEqual(first.calls_left, 2)
        self.assertEqual(first.eligible[0].fen, TASK["fen"])
        self.assertFalse(first.inspections)
        self.assertEqual(second.calls_left, 1)
        self.assertEqual(second.inspections[0].move, trial["inspections"][0]["action"])

    def test_harness_rejects_an_unknown_puzzle_before_inspecting(self):
        class InvalidPolicy:
            name = "invalid"

            def choose_puzzle(self, observation):
                return "not-an-eligible-puzzle"

        with self.assertRaisesRegex(ValueError, "ineligible"):
            run_trial([TASK], seed=42, budget=1, policy=InvalidPolicy())

    def test_same_harness_requests_a_choice_from_the_configured_model(self):
        payload = {"choices": [{"message": {"content": json.dumps({"puzzle_id": TASK["id"]})}}]}
        model = ModelPolicy("example-model", "http://127.0.0.1:11434/v1/chat/completions")
        with patch("plybench.model_policy.urlopen", return_value=BytesIO(json.dumps(payload).encode())) as send:
            trial = run_trial([TASK], seed=42, budget=1, policy=model)

        request = send.call_args.args[0]
        body = json.loads(request.data)
        observation = json.loads(body["messages"][1]["content"])
        self.assertEqual(body["model"], "example-model")
        self.assertEqual(observation["calls_left"], 1)
        self.assertEqual(trial["policy"], "model:example-model")
        self.assertEqual(trial["calls_used"], 1)
        self.assertEqual(trial["inspections"][0]["task_id"], TASK["id"])
