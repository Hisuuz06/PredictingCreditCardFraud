"""Mốc params_v7 để thử nghiệm các siêu tham số còn lại.

Các dòng có chú thích "Đã chốt" ghi lại quyết định từ thử nghiệm trước.
Các giá trị còn lại của bốn mô hình đã thử đến params_v7 được giữ làm mốc.
"""

MODEL_PARAMS = {
    "catboost": {
        "iterations": 750,  # Đã chốt theo OOF AUC.
        "depth": 4,  # Đã chốt với feature v1.
        "learning_rate": 0.05,
        "auto_class_weights": "Balanced",
        "random_seed": 42,
    },
    "lightgbm": {
        "n_estimators": 750,  # Đã chốt theo OOF AUC.
        "num_leaves": 7,  # Đã chốt với feature v1.
        "learning_rate": 0.05,
        "class_weight": "balanced",
        "random_state": 42,
    },
    "xgboost": {
        "n_estimators": 750,  # Đã chốt theo OOF AUC.
        "max_depth": 3,  # Đã chốt với feature v2.
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
    },
    "ebm": {
        "interactions": 5,  # Mốc EBM trên feature v1, Kaggle Public 0.94850.
        "max_interaction_bins": 64,  # Baseline for interaction resolution.
        "random_state": 42,
        "outer_bags": 4,
        "max_rounds": 3000,
        "n_jobs": 4,
    },
    "logistic_regression": {
        "C": 1.0,  # Đã chốt với feature v2.
        "class_weight": "balanced",
        "max_iter": 1000,
        "penalty": "l2",
        "solver": "liblinear",
        "random_state": 42,
    },
}
