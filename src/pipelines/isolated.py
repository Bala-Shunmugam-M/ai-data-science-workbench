"""
src.pipelines.isolated
======================

PURPOSE
-------
Run pipeline work for a *named* project from a long-lived Python process (for
example a FastAPI server) without touching that process's ``os.environ``.

WHY A PROCESS PER CALL
----------------------
``config.paths`` resolves the active project once, at import, and 54 modules
copy its constants with ``from config.paths import ...`` (plus module-level
derived paths and function defaults). A second project in the same process would
silently read and write the first one's workspace. Each call here therefore runs
in a fresh *spawned* interpreter whose ``WORKBENCH_PROJECT`` is set before
anything path-dependent is imported, so every caller runs exactly the code the
CLI runs.

    from src.pipelines.isolated import run_in_project
    summary = run_in_project("churn", "src.pipelines.generic_pipeline:run_full")

``target`` is ``"module:function"``; arguments and the return value must be
picklable. Exceptions raised in the child are re-raised here.

ponytail: one process per call (~3-4 s of imports). A per-call Workspace object
threaded through all modules removes that cost; do it only if it ever matters.
"""

from __future__ import annotations

import importlib
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Any


def _call(slug: str, target: str, args: tuple, kwargs: dict) -> Any:
    """Child-side entry: select the project, then import and run ``target``."""

    loaded = sys.modules.get("config.paths")
    if loaded is not None and loaded.ACTIVE_PROJECT != slug:
        # Spawn re-imports the parent's __main__ before this runs. If that
        # module imports config.paths, the paths are already frozen to another
        # project - fail loudly instead of writing into the wrong workspace.
        raise RuntimeError(
            f"config.paths was imported for '{loaded.ACTIVE_PROJECT}' before the "
            f"child could select '{slug}'. The caller's __main__ module must not "
            "import config.paths (or anything path-dependent) at top level."
        )
    os.environ["WORKBENCH_PROJECT"] = slug
    module_name, _, attr = target.partition(":")
    return getattr(importlib.import_module(module_name), attr)(*args, **kwargs)


def run_in_project(slug: str, target: str, *args: Any, **kwargs: Any) -> Any:
    """Run ``target(*args, **kwargs)`` for project ``slug`` in a fresh process."""

    if ":" not in target:
        raise ValueError(f"target must be 'module:function', got {target!r}")
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=context) as pool:
        return pool.submit(_call, slug, target, args, kwargs).result()
