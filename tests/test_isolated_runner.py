"""
Two projects, one parent process, run back to back through
``src.pipelines.isolated.run_in_project``. Each must write only into its own
workspace and never read the other's paths - the failure mode of trap #6
(import-time path constants) and of ``config.active``'s cached descriptor.
"""

from __future__ import annotations

import json
import os
import shutil
import uuid
from pathlib import Path

import pandas as pd

from src.automl.detect import detect
from src.automl.register import register_project
from src.pipelines.isolated import run_in_project

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "webapp" / "public" / "samples"
WATCHED = ("data", "artifacts", "governance", "models", "results", "workspaces")


def _snapshot(exclude: set[Path]) -> dict[str, tuple[int, int]]:
    """(mtime, size) of every file the pipeline could touch, outside ``exclude``."""

    files = [p for p in ROOT.iterdir() if p.is_file()]
    for top in WATCHED:
        files += [p for p in (ROOT / top).rglob("*") if p.is_file()]
    return {
        str(p): (p.stat().st_mtime_ns, p.stat().st_size)
        for p in files
        if not any(ws in p.parents for ws in exclude)
    }


def test_two_projects_run_back_to_back_in_their_own_workspaces():
    tag = uuid.uuid4().hex[:8]
    projects = {
        f"zz-iso-housing-{tag}": ("california-housing-sample.csv", "median_house_value", "regression"),
        f"zz-iso-churn-{tag}": ("telco-churn-sample.csv", "Churn", "classification"),
    }
    workspaces = {slug: ROOT / "workspaces" / slug for slug in projects}
    env_before = os.environ.get("WORKBENCH_PROJECT")
    try:
        for slug, (csv, target, _) in projects.items():
            df = pd.read_csv(SAMPLES / csv)
            register_project(slug, df, detect(df, target=target), slug=slug)
        before = _snapshot(set(workspaces.values()))

        summaries = {
            slug: run_in_project(slug, "src.pipelines.generic_pipeline:run_full")
            for slug in projects
        }

        # Nothing outside the two workspaces was created or modified.
        assert _snapshot(set(workspaces.values())) == before
        # The parent process's project selection was never touched.
        assert os.environ.get("WORKBENCH_PROJECT") == env_before

        for slug, (_, target, task) in projects.items():
            ws = workspaces[slug]
            other = next(w for s, w in workspaces.items() if s != slug)
            selection = json.loads((ws / "artifacts" / "final_model_selection.json").read_text())
            assert selection["task"] == task  # its own descriptor, not the first one cached
            assert target not in summaries[slug]["predictors"]

            lineage = json.loads((ws / "governance" / "lineage" / "lineage.json").read_text())
            touched = {
                Path(entry["path"])
                for node in lineage["nodes"]
                for entry in node["inputs"] + node["outputs"]
            }
            assert touched, "lineage recorded no paths"
            for path in touched:
                resolved = (ROOT / path).resolve()
                assert ws.resolve() in resolved.parents, f"{slug} touched {path}"
                assert other.resolve() not in resolved.parents
    finally:
        for ws in workspaces.values():
            shutil.rmtree(ws, ignore_errors=True)
