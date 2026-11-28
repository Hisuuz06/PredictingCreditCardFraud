"""Hyperparameters chosen from the params_v2 Kaggle comparison."""

from .params_v1 import MODEL_PARAMS as BASE_PARAMS
from .params_v2 import MODEL_PARAMS as V2_PARAMS

MODEL_PARAMS = {
    "catboost": {**BASE_PARAMS["catboost"], "depth": 5},
    "lightgbm": {**BASE_PARAMS["lightgbm"], "num_leaves": 15},
    "xgboost": {**V2_PARAMS["xgboost"], "max_depth": 5},
    "ebm": {**BASE_PARAMS["ebm"], "interactions": 5, "max_interaction_bins": 128},
    "logistic_regression": {**BASE_PARAMS["logistic_regression"], "C": 2.0},
}
