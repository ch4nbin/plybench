# PlyBench

PlyBench evaluates how language models spend a shared search budget across chess puzzles. Models get the same positions, candidate order, and inspection budget.

![Two looping mate-in-two replays with brief move notes, ending in rook and bishop checkmates.](docs/media/plybench-replay.gif)

## Current benchmark

- **Tasks.** Four mate-in-one and three mate-in-two positions serve as smoke tests. In mate-in-two, the first move must leave a mating continuation against every legal defense.
- **Model.** At each step, the model sees the eligible puzzles, previous checks, and the remaining budget. It picks the next puzzle to inspect.
- **Scoring.** The harness inspects the next candidate in that puzzle and grades one final move per puzzle. Results include solve rate and calls used. JSONL traces record each check and final submission.

In a local smoke test, Qwen2.5 0.5B solved **1/4** mate-in-one puzzles with four shared calls.

## Run locally

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Serve the model locally, then run the benchmark. The default endpoint is Ollama’s local chat completions URL. Use `--endpoint` for another compatible server running without API authentication.

```sh
.venv/bin/python -m plybench.budget_eval --model qwen2.5:0.5b --budgets 4 --trials 1 --trace traces/model.jsonl
```

Repeat `--model` to compare models served at the same endpoint. Use `--tasks path/to/puzzles.json` to supply your own puzzles. A task file is a nonempty JSON array with a unique `id` and a starting `fen` for each puzzle. `--mate-in` selects the mate goal for either the bundled suite or a custom file.

## Next milestones

- Add tactical and defensive endgame tasks with held-out puzzle batches.
- Report move quality alongside exact solve rate so near misses and blunders receive different scores.
- Run larger model comparisons on Della, benchmark deadline-aware C++ search, and train a search-allocation policy with reinforcement learning.
