# PlyBench

PlyBench is a chess benchmark for agents that decide how to spend a shared search budget. It compares scripted and language-model policies on mate-in-one and mate-in-two puzzles.

![Replay of Qwen spending four checks on four mate-in-one puzzles. It checks the promotion puzzle once and the queen endgame three times, then solves one puzzle.](docs/media/plybench-replay.gif)

*One local Qwen2.5 0.5B smoke test. The board shows each candidate move, then the grader’s verdicts on the final submissions.*

## Run locally

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m plybench.budget_eval --budgets 0 4 8 16 32 --trials 100
.venv/bin/python -m plybench.budget_eval --mate-in 2 --budgets 0 4 8 --trials 10
```

Each tool call checks one candidate first move against the chosen mate goal. In mate-in-two, the move must leave a mating continuation against every legal defense. The even policy spreads calls across puzzles. The adaptive policy prioritizes puzzles with fewer untested moves. Both policies see the same candidate order on each trial.

The runner reports solve rate and average calls used at each budget. Add `--trace traces/budget.jsonl` to save the calls and final submissions for each trial.

## Use your own puzzles or model

Pass `--tasks path/to/puzzles.json` to load any nonempty JSON array of objects with unique `id` values and chess positions in `fen`. Use `--mate-in` to select the goal for that file. The bundled positions are small smoke-test suites.

With a model already running on a local Ollama server, add `--model` to compare it with the same scripted baselines. Use `--endpoint` to point at another compatible server running without API authentication.

```sh
.venv/bin/python -m plybench.budget_eval --model YOUR_MODEL --budgets 4 --trials 1 --trace traces/model.jsonl
```

Every policy receives the same observation format and chooses a puzzle ID. The harness checks the next candidate, enforces the budget, and grades final submissions.
