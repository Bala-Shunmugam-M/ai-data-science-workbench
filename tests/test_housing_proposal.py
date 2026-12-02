"""The housing proposal must only recommend regression models.

Regression guard: once the churn classifiers joined the shared catalogue, the
housing proposal recommended them too, approval passed them on, and
``main.py all`` died in ``train`` (liblinear rejects a continuous target).
"""

import pandas as pd

from src.model_proposal import model_catalog as mc
from src.model_proposal.proposal import TARGET_COLUMN, build_proposal


def test_housing_proposal_recommends_regression_models_only():
    train = pd.DataFrame({"x": [1.0, 2.0, 3.0], TARGET_COLUMN: [10.0, 20.0, 30.0]})
    proposal = build_proposal(train)

    assert proposal["recommended_models"] == mc.models_for_task("regression")
    assert {m["task"] for m in proposal["candidate_catalog"]} == {"regression"}
