"""Baseline hyperparameters for the ML trainers."""

MODEL_PARAMS = {
    "catboost": {
        "iterations": 500,
        "depth": 6,
        "learning_rate": 0.05,
        "auto_class_weights": "Balanced",
        "random_seed": 42,
    },
    "lightgbm": {
        "n_estimators": 500,
        "num_leaves": 31,
        "learning_rate": 0.05,
        "class_weight": "balanced",
        "random_state": 42,
    },
    "xgboost": {
        "n_estimators": 500,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
    },
    "ebm": {
        "interactions": 0,
        "random_state": 42,
        "outer_bags": 4,
        "max_rounds": 3000,
        "n_jobs": 4,
    },
    "logistic_regression": {
        "C": 1.0,
        "class_weight": "balanced",
        "max_iter": 1000,
        "penalty": "l2",
        "solver": "liblinear",
        "random_state": 42,
    },
}
