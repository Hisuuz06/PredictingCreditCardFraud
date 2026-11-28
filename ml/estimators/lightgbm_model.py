from __future__ import annotations

from lightgbm import LGBMClassifier

from ml.model_configs import get_model_params


def build_model(**overrides) -> LGBMClassifier:
    params = get_model_params("lightgbm")
    params.update(overrides)
    return LGBMClassifier(
        objective="binary",
        n_jobs=-1,
        verbosity=-1,
        **params,
    )
