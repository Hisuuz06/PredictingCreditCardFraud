"""Follow-up tree complexity experiment with the v4 settings as control."""

from .params_v4 import MODEL_PARAMS as V4_PARAMS

MODEL_PARAMS = {
    "catboost": {**V4_PARAMS["catboost"], "depth": 3},
    "lightgbm": {**V4_PARAMS["lightgbm"], "num_leaves": 5},
    "xgboost": {**V4_PARAMS["xgboost"], "max_depth": 2},
    "logistic_regression": V4_PARAMS["logistic_regression"].copy(),
}
