"""Evaluate 1000 boosting rounds against the 750-round reference."""

from .params_final import MODEL_PARAMS as FINAL_PARAMS

MODEL_PARAMS = {
    "catboost": {**FINAL_PARAMS["catboost"], "iterations": 1000},
    "lightgbm": {**FINAL_PARAMS["lightgbm"], "n_estimators": 1000},
    "xgboost": {**FINAL_PARAMS["xgboost"], "n_estimators": 1000},
    "logistic_regression": FINAL_PARAMS["logistic_regression"].copy(),
}
