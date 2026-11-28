"""Train ML models using FeaturePipeline v1 and/or v2.

Run from the project root:
    python -m ml.scripts.train_ml_feature_versions
    python -m ml.scripts.train_ml_feature_versions --version v1
    python -m ml.scripts.train_ml_feature_versions --version v2

Each version uses the shared five-fold assignment. Models, CV metrics, and OOF
predictions use names such as ml_feature_param/ml_feature_v1_params_v1.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TRAIN_PATH = ROOT / "data" / "raw" / "train.csv"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.model_configs import (
    DEFAULT_PARAMS_VERSION, EARLY_STOPPING_MODELS, PARAMS_VERSIONS, get_model_params,
)
from ml.trainers.train_catboost import train_catboost
from ml.trainers.train_ebm import train_ebm
from ml.trainers.train_lightgbm import train_lightgbm
from ml.trainers.train_logistic_regression import train_logistic_regression
from ml.trainers.train_xgboost import train_xgboost


TRAINERS = {
    "logistic_regression": train_logistic_regression,
    "catboost": train_catboost,
    "lightgbm": train_lightgbm,
    "xgboost": train_xgboost,
    "ebm": train_ebm,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version", choices=("all", "v1", "v2"), default="all",
        help="FeaturePipeline version to train (default: both v1 and v2).",
    )
    parser.add_argument("--model", choices=("all", *TRAINERS), default="all")
    parser.add_argument(
        "--params-version", choices=PARAMS_VERSIONS, default=DEFAULT_PARAMS_VERSION,
        help="Named hyperparameter configuration.",
    )
    parser.add_argument(
        "--early-stopping-rounds", type=int, default=0, metavar="N",
        help="Stop after N rounds without validation AUC improvement. With --model all, train only tree models.",
    )
    args = parser.parse_args()
    if args.early_stopping_rounds < 0:
        parser.error("--early-stopping-rounds must be non-negative.")
    models = tuple(PARAMS_VERSIONS[args.params_version]) if args.model == "all" else (args.model,)
    if args.early_stopping_rounds:
        models = tuple(name for name in models if name in EARLY_STOPPING_MODELS)
        if not models:
            parser.error("Early stopping requires CatBoost, LightGBM, or XGBoost.")
    for model_name in models:
        try:
            get_model_params(model_name, args.params_version)
        except ValueError as error:
            parser.error(str(error))

    train_columns = pd.read_csv(TRAIN_PATH, nrows=0).columns.tolist()
    if not {"id", "is_fraud"}.issubset(train_columns):
        raise ValueError("train.csv must contain id and is_fraud columns.")
    feature_columns = [c for c in train_columns if c not in {"id", "is_fraud"}]
    versions = ("v1", "v2") if args.version == "all" else (args.version,)

    for version in versions:
        print(f"\n========== FeaturePipeline {version} ==========", flush=True)
        for model_name in models:
            print(f"\n=== {model_name} ({version}, {args.params_version}) ===", flush=True)
            options = {"feature_version": version, "params_version": args.params_version}
            if args.early_stopping_rounds:
                options["early_stopping_rounds"] = args.early_stopping_rounds
            TRAINERS[model_name](feature_columns, **options)


if __name__ == "__main__":
    main()
