"""Named hyperparameter sets for the ML trainers."""

from . import params_final, params_v1, params_v2, params_v3, params_v4, params_v5, params_v6, params_v7, params_v8, params_v9

DEFAULT_PARAMS_VERSION = "params_v1"
PARAMS_VERSIONS = {
    "params_v1": params_v1.MODEL_PARAMS,
    "params_v2": params_v2.MODEL_PARAMS,
    "params_v3": params_v3.MODEL_PARAMS,
    "params_v4": params_v4.MODEL_PARAMS,
    "params_v5": params_v5.MODEL_PARAMS,
    "params_v6": params_v6.MODEL_PARAMS,
    "params_v7": params_v7.MODEL_PARAMS,
    "params_v8": params_v8.MODEL_PARAMS,
    "params_v9": params_v9.MODEL_PARAMS,
    "params_final": params_final.MODEL_PARAMS,
    "ebm_interactions_0": {"ebm": params_v1.MODEL_PARAMS["ebm"].copy()},
    "ebm_interactions_5": {"ebm": {**params_v1.MODEL_PARAMS["ebm"], "interactions": 5}},
}
MODEL_NAMES = tuple(params_v1.MODEL_PARAMS)
EARLY_STOPPING_MODELS = ("catboost", "lightgbm", "xgboost")


def get_model_params(model_name: str, params_version: str = DEFAULT_PARAMS_VERSION) -> dict:
    if params_version not in PARAMS_VERSIONS:
        raise ValueError(f"Unknown parameter version: {params_version}")
    configurations = PARAMS_VERSIONS[params_version]
    if model_name not in configurations:
        raise ValueError(f"{params_version} has no configuration for {model_name}")
    return configurations[model_name].copy()


def experiment_name(
    feature_version: str | None, params_version: str, early_stopping_rounds: int = 0
) -> str:
    if early_stopping_rounds < 0:
        raise ValueError("early_stopping_rounds must be non-negative.")
    suffix = f"_es{early_stopping_rounds}" if early_stopping_rounds else ""
    if feature_version is not None:
        return f"ml_feature_param/ml_feature_{feature_version}_{params_version}{suffix}"
    if params_version == DEFAULT_PARAMS_VERSION:
        return f"ml_baseline{suffix}"
    return f"ml_baseline_{params_version}{suffix}"
