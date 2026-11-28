"""Experimental hyperparameters with one change per model."""

from .params_v1 import MODEL_PARAMS as BASE_PARAMS

MODEL_PARAMS = {
    "catboost": {**BASE_PARAMS["catboost"], "depth": 7},
    "lightgbm": {**BASE_PARAMS["lightgbm"], "num_leaves": 63},
    "xgboost": {**BASE_PARAMS["xgboost"], "max_depth": 4},
    "ebm": {**BASE_PARAMS["ebm"], "interactions": 5, "max_interaction_bins": 32},
    "logistic_regression": {**BASE_PARAMS["logistic_regression"], "C": 0.1},
}
