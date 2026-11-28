"""Evaluate 750 boosting rounds against the 500-round reference."""

from .params_final import MODEL_PARAMS as FINAL_PARAMS

MODEL_PARAMS = {
    "catboost": {**FINAL_PARAMS["catboost"], "iterations": 750},
    "lightgbm": {**FINAL_PARAMS["lightgbm"], "n_estimators": 750},
    "xgboost": {**FINAL_PARAMS["xgboost"], "n_estimators": 750},
    "logistic_regression": FINAL_PARAMS["logistic_regression"].copy(),
}
