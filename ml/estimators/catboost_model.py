from __future__ import annotations

from catboost import CatBoostClassifier

from ml.model_configs import get_model_params


def build_model(**overrides) -> CatBoostClassifier:
    if "random_state" in overrides:
        overrides["random_seed"] = overrides.pop("random_state")
    params = get_model_params("catboost")
    params.update(overrides)
    return CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="AUC",
        verbose=False,
        allow_writing_files=False,
        **params,
    )
