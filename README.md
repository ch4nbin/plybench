# PlyBench

PlyBench evaluates how language models make chess decisions with limited search. Each model plays every puzzle and gets the same inspection budget per position.

![Two looping mate-in-two replays with brief move notes, ending in rook and bishop checkmates.](docs/media/plybench-replay.gif)

## Current benchmark

- **Tasks.** Four mate-in-one and three mate-in-two positions serve as smoke tests. In mate-in-two, the first move must leave a mating continuation against every legal defense.
- **Model.** On each puzzle the model chooses a candidate to inspect or submits its final move. An inspection shows the resulting position and legal replies. The model submits its own answer even at zero checks.
- **Scoring.** The verifier grades the submission. A second pass labels inspected moves as winning, non-winning, repeated, or invalid. The runner reports exact solve rate and mean reward separately. JSONL traces include each decision, its evidence, and its grade.

A correct submission starts at **1.00**. Finding a winning candidate and missing the final answer starts at **0.50**. Every inspection costs **0.02**, with **0.03** extra for a repeat or invalid move. The total deduction is capped at **0.25**, and reward stays at or above zero.

## Run locally

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Serve the model locally, then run the benchmark. The default endpoint is Ollama’s local chat completions URL. Use `--endpoint` for another compatible server running without API authentication.

```sh
.venv/bin/python -m plybench.budget_eval --model qwen2.5:0.5b --budgets 0 2 --trials 1 --trace traces/model.jsonl
```

Repeat `--model` to compare models served at the same endpoint. Use `--tasks path/to/puzzles.json` to supply your own puzzles. A task file is a nonempty JSON array with a unique `id` and a starting `fen` for each puzzle. `--mate-in` selects the mate goal for either the bundled suite or a custom file.

## Next milestones

- Add tactical and defensive endgame tasks with held-out puzzle batches.
- Add position-quality grading so legal near misses and blunders receive different scores.
- Run larger model comparisons on Della, benchmark deadline-aware C++ search, and train a search-allocation policy with reinforcement learning.

The replay GIF uses [Cardinal pieces by sadsnake1](https://github.com/lichess-org/lila/tree/master/public/piece/cardinal), animated on a grayscale board. The GIF is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
