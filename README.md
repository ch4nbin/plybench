# PlyBench

PlyBench measures how chess agents spend a shared search budget. Given the same puzzles and the same number of moves they can inspect, which policy solves more?

![Two looping mate-in-two replays with brief move notes, ending in rook and bishop checkmates.](docs/media/plybench-replay.gif)

## Current benchmark

- **Tasks.** Four mate-in-one and three mate-in-two positions serve as smoke tests. In mate-in-two, the first move must leave a mating continuation against every legal defense.
- **Policies.** Even allocation spreads checks across puzzles. Adaptive allocation favors puzzles with fewer untested moves. An optional language model can make the same next-puzzle decision through a local chat completions endpoint.
- **Harness.** Policies get the same positions, candidate order, and budget. The harness checks the next candidate, grades one final move per puzzle, and reports solve rate and calls used. JSONL traces capture every check and submission.

In one local Qwen2.5 0.5B smoke test, with four calls shared across four mate-in-one puzzles, Qwen and even allocation each solved **1/4**. Adaptive allocation solved **2/4**.

## Run locally

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m plybench.budget_eval --budgets 0 4 8 16 32 --trials 100
.venv/bin/python -m plybench.budget_eval --mate-in 2 --budgets 0 4 8 --trials 10
```

Add `--trace traces/budget.jsonl` to save a JSONL trace. To supply your own puzzles, pass `--tasks path/to/puzzles.json`. The file is a nonempty array of objects with unique `id` values and starting positions in `fen`. `--mate-in` sets the goal for the file.

To compare a model with both scripted policies, serve it locally and run the command below. Pass `--endpoint` to use another compatible local server without API authentication.

```sh
.venv/bin/python -m plybench.budget_eval --model qwen2.5:0.5b --budgets 4 --trials 1 --trace traces/model.jsonl
```

## Next milestones

- Add tactical and defensive endgame tasks with held-out puzzle batches.
- Report move quality alongside exact solve rate so near misses and blunders receive different scores.
- Run larger model comparisons on Della, benchmark deadline-aware C++ search, and train a search-allocation policy with reinforcement learning.
