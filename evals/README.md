# Evals

## Bug-fix tasks

`tasks/bugfix.json` has 15 tasks over three small Python repos in `repos/`
(`textkit`, `ledger`, `algos`). Each task plants one bug with exact text edits and
gives the agent an issue written the way a user would report it. The agent works
in a fresh copy of the repo with every tool call approved and no memory. A task
passes when the harness's own test run passes afterwards and nothing under
`tests/` changed.

`tasks/hard.json` has 5 harder tasks on the same repos: two bugs in two files,
issues that give only a symptom, BFS turned into DFS, a Unicode normalisation bug.

```bash
uv run harness eval                          # all tasks, baseline
uv run harness eval --plan --check           # with planning and self-checks
uv run harness eval tasks/hard.json          # the hard set
uv run harness eval --task algos-merge-touching --keep ws   # one task, keep its folder
uv run harness eval-report results/A.json results/B.json    # compare runs
```

Results go to `results/` as one JSON file per run, named after the time, the model
and the options. A run stops early, marked incomplete, if the daily quota runs out.

The normal test suite checks the dataset itself: each clean repo passes its tests
and each planted bug makes them fail (`tests/evals/test_tasks.py`).

## Retrieval

`retrieval/gfs.json` holds 24 questions about GFS for the code-search server:

```bash
uv run harness-code-search eval --repo ../gfs evals/retrieval/gfs.json
```
