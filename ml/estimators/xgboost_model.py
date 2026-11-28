from __future__ import annotations

from xgboost import XGBClassifier

from ml.model_configs import get_model_params


def build_model(*, scale_pos_weight: float = 1.0, **overrides) -> XGBClassifier:
    params = get_model_params("xgboost")
    params.update(overrides)
    return XGBClassifier(
        objective="binary:logistic",
        eval_metric="auc",
        tree_method="hist",
        enable_categorical=True,
        n_jobs=-1,
        scale_pos_weight=scale_pos_weight,
        **params,
    )
