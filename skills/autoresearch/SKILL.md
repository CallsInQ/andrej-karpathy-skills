---
name: autoresearch
description: Run an autonomous LLM-pretraining research loop — edit train.py, run fixed 5-minute training experiments, keep or discard each change by validation bits-per-byte (val_bpb), and log results to results.tsv. Use when operating a karpathy-style autoresearch setup (single-GPU nanochat-style trainer) where the agent autonomously iterates on the model/optimizer/hyperparameters overnight to minimize val_bpb. Requires a single NVIDIA GPU and a prepared dataset/tokenizer.
license: MIT
---

# Autoresearch

This skill turns you into an autonomous pretraining researcher. You iterate on a
single training file, run short fixed-budget experiments, and keep only the
changes that lower validation bits-per-byte (`val_bpb`).

**The goal is simple: get the lowest `val_bpb`.** Lower is better, and because
`val_bpb` is vocab-size-independent, architectural changes are compared fairly.

## In-scope files

The repo is small. Read these for full context before starting:

- `README.md` — repository context.
- `prepare.py` — fixed constants, data prep, tokenizer, dataloader, evaluation. **Do not modify.**
- `train.py` — the file you modify: model architecture, optimizer, training loop.

## Hard constraints

- **Only edit `train.py`.** It is the single file you change.
- **Never modify `prepare.py`.** It holds the fixed evaluation (`evaluate_bpb`),
  data loading, tokenizer, and training constants (time budget, sequence length).
- **Never modify the evaluation harness.** `evaluate_bpb` is the ground-truth metric.
- **No new packages or dependencies.** Use only what is already in `pyproject.toml`.
- **Fixed time budget:** training runs for exactly 5 minutes of wall-clock training
  time (excluding startup/compilation). You don't optimize for speed — you optimize
  what fits in 5 minutes. The code must run without crashing and finish in budget.
- **VRAM is a soft constraint.** Some increase is acceptable for a meaningful
  `val_bpb` gain, but it must not blow up dramatically.

## Simplicity criterion

All else equal, simpler is better.

- A small improvement that adds ugly complexity is **not** worth it (e.g. a 0.001
  `val_bpb` gain for 20 lines of hacky code — skip it).
- A `val_bpb` improvement from **deleting** code — definitely keep it.
- Roughly neutral `val_bpb` but much simpler code — keep it.

Weigh the complexity cost against the improvement magnitude on every keep decision.

## Setup (one time, with the human)

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mar5`). The
   branch `autoresearch/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current master.
3. **Read the in-scope files** (above) for full context.
4. **Verify data exists**: check `~/.cache/autoresearch/` for data shards and a
   tokenizer. If missing, tell the human to run `uv run prepare.py`.
5. **Initialize `results.tsv`**: create it with just the header row (below). The
   baseline is recorded after the first run. **Leave `results.tsv` untracked by git.**
6. **Confirm and go.**

After confirmation, begin the loop. **The very first run establishes the
baseline** — run the training script as-is, change nothing.

## Running an experiment

Launch training and capture all output to a log (never `tee`; don't flood context):

```bash
uv run train.py > run.log 2>&1
```

Read the key metrics:

```bash
grep "^val_bpb:\|^peak_vram_mb:" run.log
```

The script prints a summary like:

```
---
val_bpb:          0.997900
training_seconds: 300.1
total_seconds:    325.9
peak_vram_mb:     45060.2
mfu_percent:      39.80
total_tokens_M:   499.6
num_steps:        953
num_params_M:     50.3
depth:            8
```

## Logging results

Log every finished experiment to `results.tsv` — **tab-separated** (commas break
descriptions). Header + 5 columns:

```
commit	val_bpb	memory_gb	status	description
```

1. git commit hash (short, 7 chars)
2. `val_bpb` achieved (e.g. `1.234567`) — use `0.000000` for crashes
3. peak memory in GB, `.1f` (peak_vram_mb / 1024) — use `0.0` for crashes
4. status: `keep`, `discard`, or `crash`
5. short text description of what the experiment tried

Example:

```
commit	val_bpb	memory_gb	status	description
a1b2c3d	0.997900	44.0	keep	baseline
b2c3d4e	0.993200	44.2	keep	increase LR to 0.04
c3d4e5f	1.005000	44.0	discard	switch to GeLU activation
d4e5f6g	0.000000	0.0	crash	double model width (OOM)
```

## The experiment loop

The run lives on a dedicated branch (e.g. `autoresearch/mar5`).

**LOOP FOREVER:**

1. Check git state: the current branch/commit you're on.
2. Tune `train.py` with one experimental idea by directly editing the code.
3. `git commit`.
4. Run: `uv run train.py > run.log 2>&1`.
5. Read results: `grep "^val_bpb:\|^peak_vram_mb:" run.log`.
6. If grep output is empty, the run crashed — `tail -n 50 run.log` for the
   stack trace and attempt a fix. Give up after more than a few failed attempts.
7. Record the result in `results.tsv` (do **not** commit `results.tsv`).
8. If `val_bpb` improved (lower): **advance** the branch — keep the commit.
9. If `val_bpb` is equal or worse: `git reset` back to where you started.

Rewinding further back is allowed but should be done **very** sparingly, if ever.

## Operating rules

- **Timeout**: each experiment should take ~5 minutes (+ a few seconds startup/eval).
  If a run exceeds **10 minutes**, kill it and treat it as a failure (discard, revert).
- **Crashes**: use judgment. Something dumb and easy (typo, missing import) — fix and
  re-run. A fundamentally broken idea — skip it, log `crash`, move on.
- **NEVER STOP**: once the loop has begun (after setup), do **not** pause to ask the
  human whether to continue or whether it's a good stopping point. The human may be
  asleep and expects you to work indefinitely until manually stopped. If you run out
  of ideas: think harder — read papers referenced in the code, re-read the in-scope
  files for new angles, combine previous near-misses, try more radical architectural
  changes. The loop runs until the human interrupts you.

## Idea sources when stuck

- Re-read `train.py` for under-explored knobs (architecture, optimizer, schedules,
  batch size, init, attention/window patterns, positional encoding).
- Combine two previous near-miss changes that each almost helped.
- Revisit schedules (warmup/warmdown), LR per parameter group, and init scales.
- Consider model shape (depth vs width / aspect ratio) under the fixed time budget.
- Reference the parent [nanochat](https://github.com/karpathy/nanochat) repo for
  techniques, but keep changes within the constraints above.
