# PlyBench

PlyBench is a chess benchmark for agents that decide how to spend a shared search budget. The current experiment compares two scripted policies on four mate-in-one puzzles.

## Run locally

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python budget_eval.py --budgets 0 4 8 16 32 --trials 100
```

Each tool call checks one candidate move for checkmate. The even policy spreads calls across puzzles. The adaptive policy prioritizes puzzles with fewer untested moves. Both policies see the same candidate order on each trial.

The runner reports solve rate and average calls used at each budget. Add `--trace traces/budget.jsonl` to save the calls and final submissions for each trial.
