# Running a named project from another Python process

`src/pipelines/isolated.py` lets a long-lived Python process (a FastAPI server,
a notebook, a test) run pipeline work for **any** project without setting
`WORKBENCH_PROJECT` in its own environment.

```python
from src.pipelines.isolated import run_in_project

summary = run_in_project("churn", "src.pipelines.generic_pipeline:run_full")
run_in_project("telco-churn-sample", "src.pipelines.generic_pipeline:run_prep")
run_in_project("california-housing", "main:main", ["all"])   # any CLI command
```

- `target` is `"module:function"`. Positional and keyword arguments are passed
  through. Arguments and the return value must be picklable. An exception
  raised by the target is re-raised in the caller.
- Each call runs in a fresh **spawned** interpreter with `WORKBENCH_PROJECT`
  set to the slug before anything path-dependent is imported. Calls for
  different projects therefore cannot see each other's paths.
  `tests/test_isolated_runner.py` proves this for two projects run back to back.
  Concurrent calls are untested. Two concurrent calls for the *same* project
  would race on its files, just as two CLI runs would.
- Both workspace layouts work as before: `california-housing` is the flat repo
  root, and every other slug is `workspaces/<slug>/`.
- The CLI, `webapi/bridge.py` and the Streamlit app are unchanged. They still
  select the project with `WORKBENCH_PROJECT`.

## Why a process per call, and not a `paths_for(slug)` object

`config/paths.py` resolves the project at import, and 54 modules copy its
constants with `from config.paths import ...`. They also have 50 module-level
paths and 43 function defaults derived from those constants (AST scan,
2026-12-02). Python evaluates all of these exactly once, so no change inside
`config/paths.py` can make them per-call. `config.active.active_dataset()` is
also cached, so an in-process switch would keep the first project's task and
target. Making everything per-call means rewriting about 135 sites. A fresh
process gives the same isolation with zero changes to pipeline code, so the
graded metrics stay byte-identical by construction.

**Cost:** importing the pipeline in the child takes about 3–4 s per call (measured
on the development PC).

**One rule for callers:** the caller's `__main__` module must not import
`config.paths`, or anything that imports it, at top level. Spawn re-imports the
caller's `__main__` in the child before the project is selected. If that
happens, `run_in_project` raises a `RuntimeError` instead of writing into the
wrong workspace.
