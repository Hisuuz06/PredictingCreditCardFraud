"""Follow-up hyperparameters based on the best OOF AUC for each tree model."""

from .params_v1 import MODEL_PARAMS as V1_PARAMS
from .params_v2 import MODEL_PARAMS as V2_PARAMS
from .params_v3 import MODEL_PARAMS as V3_PARAMS

MODEL_PARAMS = {
    "catboost": {**V3_PARAMS["catboost"], "depth": 4},
    "lightgbm": {**V3_PARAMS["lightgbm"], "num_leaves": 7},
    "xgboost": {**V2_PARAMS["xgboost"], "max_depth": 3},
    "logistic_regression": V1_PARAMS["logistic_regression"].copy(),
}
