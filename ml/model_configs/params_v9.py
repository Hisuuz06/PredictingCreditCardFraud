"""Shallow additive-friendly GBDT params with early stopping and no class reweighting."""

MODEL_PARAMS = {
    "lightgbm": {
        "n_estimators": 4000,
        "num_leaves": 3,
        "max_depth": 2,
        "learning_rate": 0.03,
        "min_child_samples": 100,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "max_bin": 512,
        "metric": "auc",
        "random_state": 42,
    },
    "catboost": {
        "iterations": 4000,
        "depth": 2,
        "learning_rate": 0.04,
        "l2_leaf_reg": 5.0,
        "random_seed": 42,
    },
    "xgboost": {
        "n_estimators": 4000,
        "max_depth": 2,
        "learning_rate": 0.03,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 20,
        "max_bin": 512,
        "reg_lambda": 2.0,
        "scale_pos_weight": 1.0,
        "early_stopping_rounds": 100,
        "random_state": 42,
    },
}
