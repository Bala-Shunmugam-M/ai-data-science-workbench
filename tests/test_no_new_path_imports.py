"""
Ratchet: no NEW module may copy project-dependent constants out of
``config.paths``.

``from config.paths import X`` freezes the active project into the importing
module at import time (ml-pipeline-traps #6), which is why multi-project callers
need ``src.pipelines.isolated``. These modules already do it; the list may only
shrink. Project-independent names (PROJECT_ROOT, CONFIG_DIR, ensure_dir[s]) are
fine anywhere.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT_INDEPENDENT = {"PROJECT_ROOT", "CONFIG_DIR", "ensure_dir", "ensure_dirs"}
SKIP_DIRS = {".venv", "node_modules", "_site"}

ALLOWED = {
    "app/main.py",
    "app/pages/1_Dashboard.py",
    "app/pages/2_Data.py",
    "app/pages/3_EDA.py",
    "app/pages/4_Features.py",
    "app/pages/5_Modeling.py",
    "app/pages/6_Evaluation.py",
    "app/pages/7_Explainability.py",
    "app/pages/8_Governance.py",
    "app/pages/9_Reports.py",
    "config/active.py",
    "src/artifacts/artifact_store.py",
    "src/artifacts/experiment_tracker.py",
    "src/artifacts/model_registry.py",
    "src/automl/report.py",
    "src/connectors/kaggle_connector.py",
    "src/data_manager/data_manager.py",
    "src/data_manager/data_validator.py",
    "src/domain/data_profile.py",
    "src/eda/analysis_summary.py",
    "src/eda/explorer.py",
    "src/eda/understanding.py",
    "src/explainability/drivers.py",
    "src/explainability/interpretation.py",
    "src/explainability/shap_explainer.py",
    "src/feature_engineering/feature_proposal.py",
    "src/feature_engineering/pipeline.py",
    "src/governance/approvals.py",
    "src/governance/audit_logger.py",
    "src/governance/decision_tracker.py",
    "src/governance/lineage_tracker.py",
    "src/model_evaluation/evaluator.py",
    "src/model_proposal/proposal.py",
    "src/model_training/trainer.py",
    "src/pipelines/churn_pipeline.py",
    "src/pipelines/eda_pipeline.py",
    "src/pipelines/feature_pipeline.py",
    "src/pipelines/generic_pipeline.py",
    "src/pipelines/preprocessing_pipeline.py",
    "src/pipelines/proposal_pipeline.py",
    "src/pipelines/trust_pipeline.py",
    "src/preprocessing/imputer.py",
    "src/preprocessing/pipeline.py",
    "src/preprocessing/splitter.py",
    "src/reporting/html_reporter.py",
    "src/reporting/report_generator.py",
    "src/trust/calibration.py",
    "src/trust/fairness.py",
    "src/trust/model_card.py",
    "src/trust/robust_importance.py",
    "src/trust/subject.py",
    "src/utils/logging_utils.py",
    "src/workflow/orchestrator.py",
    "src/workflow/pipeline_builder.py",
}


def _importers() -> set[str]:
    found = set()
    for path in ROOT.rglob("*.py"):
        rel = path.relative_to(ROOT)
        if SKIP_DIRS & set(rel.parts) or rel.as_posix() == "config/paths.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module == "config.paths"
            for alias in node.names
        }
        if names - PROJECT_INDEPENDENT:
            found.add(rel.as_posix())
    return found


def test_no_new_module_freezes_project_paths():
    new = sorted(_importers() - ALLOWED)
    assert not new, (
        f"{new} import project-dependent constants from config.paths, which freezes "
        "the active project at import. Take paths as parameters, or, if this is "
        "unavoidable, add the file to ALLOWED on purpose."
    )
