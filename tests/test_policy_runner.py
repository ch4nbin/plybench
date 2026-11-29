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
                 "--model", "example", "--budgets", "0"], capture_output=True, text=True,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("1 puzzle", result.stdout)

    def test_cli_requires_a_model(self):
        result = subprocess.run(
            [sys.executable, "-m", "plybench.budget_eval", "--budgets", "0"],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("required: --model", result.stderr)

    def test_cli_only_scores_the_models_requested(self):
        requests = []

        def model_response(request, timeout):
            requests.append(json.loads(request.data))
            content = json.dumps({"puzzle_id": TASK["id"]})
            return BytesIO(json.dumps({"choices": [{"message": {"content": content}}]}).encode())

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
        self.assertTrue(all(row["calls_used"] == 1 for row in rows))
        self.assertEqual(rows[0]["submissions"], rows[1]["submissions"])

    def test_failed_model_run_preserves_existing_trace(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.jsonl"
            prior_run = '{"existing": "completed run"}\n'
            trace.write_text(prior_run)
            args = ["budget_eval", "--model", "example", "--trace", str(trace)]
            with patch.object(sys, "argv", args), patch.object(
                ModelPolicy, "choose_puzzle", side_effect=RuntimeError("model unavailable")
            ):
                with self.assertRaisesRegex(RuntimeError, "model unavailable"):
                    main()
            self.assertEqual(trace.read_text(), prior_run)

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
