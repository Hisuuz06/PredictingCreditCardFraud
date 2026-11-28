from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from features.feature_pipeline import FeaturePipeline
from ml.model_configs import DEFAULT_PARAMS_VERSION, EARLY_STOPPING_MODELS, experiment_name

ROOT = Path(__file__).resolve().parents[2]
TRAIN_PATH = ROOT / "data" / "raw" / "train.csv"
FOLDS_PATH = ROOT / "validation" / "folds.csv"
N_FOLDS = 5

ModelFactory = Callable[[pd.DataFrame, pd.Series, list[str]], Any]
FitPredict = Callable[
    [Any, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, list[str]],
    np.ndarray,
]
SaveModel = Callable[[Any, Path], None]


def train_cross_validation(
    model_name: str,
    model_extension: str,
    feature_columns: list[str],
    model_factory: ModelFactory,
    fit_predict: FitPredict,
    save_model: SaveModel,
    feature_version: str | None = None,
    params_version: str = DEFAULT_PARAMS_VERSION,
    model_params: dict | None = None,
    early_stopping_rounds: int = 0,
) -> None:
    run_name = experiment_name(feature_version, params_version, early_stopping_rounds)
    if early_stopping_rounds and model_name not in EARLY_STOPPING_MODELS:
        raise ValueError(f"Early stopping is not supported for {model_name}.")
    if not FOLDS_PATH.is_file():
        raise FileNotFoundError(
            "Missing validation/folds.csv. Run "
            "`python validation\\make_folds.py` first."
        )

    train = pd.read_csv(TRAIN_PATH)
    folds = pd.read_csv(FOLDS_PATH)
    if not {"id", "is_fraud"}.issubset(train.columns):
        raise ValueError("train.csv must contain id and is_fraud columns.")
    if not {"id", "fold"}.issubset(folds.columns):
        raise ValueError("folds.csv must contain id and fold columns.")
    if train["id"].duplicated().any() or folds["id"].duplicated().any():
        raise ValueError("IDs must be unique in train.csv and folds.csv.")
    if set(train["id"]) != set(folds["id"]):
        raise ValueError("IDs in folds.csv must match IDs in train.csv.")

    data = train.merge(
        folds[["id", "fold"]],
        on="id",
        how="left",
        validate="one_to_one",
        sort=False,
    )
    if data["fold"].isna().any():
        raise ValueError("Every training row must have a fold assignment.")
    if set(data["fold"].unique()) != set(range(N_FOLDS)):
        raise ValueError(f"folds.csv must contain folds 0 through {N_FOLDS - 1}.")

    if not feature_columns:
        raise ValueError("feature_columns must contain at least one feature.")
    missing_features = set(feature_columns) - set(train.columns)
    excluded_features = set(feature_columns) & {"id", "is_fraud"}
    if missing_features or excluded_features:
        raise ValueError(
            "Invalid feature_columns: "
            f"missing={sorted(missing_features)}, excluded={sorted(excluded_features)}"
        )
    labels = data["is_fraud"].astype(int)

    fold_scale_pos_weights = []
    fold_results: list[dict[str, float | int]] = []
    oof_parts: list[pd.DataFrame] = []
    for fold in range(N_FOLDS):
        validation_mask = data["fold"] == fold
        training_mask = ~validation_mask
        if feature_version is None:
            X_train = data.loc[training_mask, feature_columns]
            X_validation = data.loc[validation_mask, feature_columns]
        else:
            # Keep the fold assignment out of the model input. It is only
            # bookkeeping used to create the CV split.
            pipeline_columns = ["id", *feature_columns, "is_fraud"]
            raw_train = data.loc[training_mask, pipeline_columns]
            raw_validation = data.loc[validation_mask, pipeline_columns]
            feature_pipeline = FeaturePipeline(version=feature_version).fit(raw_train)
            X_train = feature_pipeline.transform(raw_train)
            X_validation = feature_pipeline.transform(raw_validation)
        categorical_columns = X_train.select_dtypes(
            include=["object", "category", "string"]
        ).columns.tolist()
        y_train = labels.loc[training_mask]
        y_validation = labels.loc[validation_mask]
        model = model_factory(
            X_train,
            y_train,
            categorical_columns,
        )
        if model_name == "xgboost" and model_params is not None:
            fold_scale_pos_weights.append(model.get_params()["scale_pos_weight"])
        predictions = np.asarray(
            fit_predict(
                model,
                X_train,
                y_train,
                X_validation,
                y_validation,
                categorical_columns,
            ),
            dtype=np.float64,
        ).reshape(-1)
        if len(predictions) != len(y_validation):
            raise RuntimeError(f"Fold {fold} returned the wrong number of predictions.")
        if not np.isfinite(predictions).all() or (
            (predictions < 0) | (predictions > 1)
        ).any():
            raise RuntimeError(f"Fold {fold} predictions must be finite probabilities.")

        fold_auc = float(roc_auc_score(y_validation, predictions))
        fold_result = {"fold": fold, "roc_auc": fold_auc}
        if early_stopping_rounds:
            if model_name == "catboost":
                best_round = model.tree_count_
            elif model_name == "lightgbm":
                best_round = model.best_iteration_
            else:
                best_round = model.best_iteration + 1
            fold_result["best_round"] = best_round
        fold_results.append(fold_result)
        oof_parts.append(
            pd.DataFrame(
                {
                    "id": data.loc[validation_mask, "id"].to_numpy(),
                    "fold": fold,
                    "y_true": y_validation.to_numpy(),
                    "oof_prediction": predictions,
                }
            )
        )

        model_dir = ROOT / "models" / run_name
        model_path = model_dir / f"{model_name}_fold_{fold}.{model_extension}"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        save_model(model, model_path)
        if feature_version is not None:
            import joblib

            joblib.dump(feature_pipeline, model_dir / f"{model_name}_features_fold_{fold}.joblib")
        best_round_note = f" | best_round={best_round}" if early_stopping_rounds else ""
        print(f"Fold {fold}: ROC AUC={fold_auc:.6f}{best_round_note}")

    results = pd.DataFrame(fold_results)
    oof = pd.concat(oof_parts, ignore_index=True)
    if len(oof) != len(train) or oof["id"].duplicated().any():
        raise RuntimeError("OOF output must contain exactly one row per training ID.")

    evaluation_dir = ROOT / "evaluation" / run_name
    predictions_dir = ROOT / "predictions" / "oof" / run_name
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(evaluation_dir / f"{model_name}_cv_results.csv", index=False)
    oof.to_csv(predictions_dir / f"{model_name}_oof.csv", index=False)

    print(f"Mean ROC AUC: {results['roc_auc'].mean():.6f}")
    print(f"Std ROC AUC:  {results['roc_auc'].std(ddof=1):.6f}")
    oof_auc = roc_auc_score(oof["y_true"], oof["oof_prediction"])
    if model_params is not None:
        metadata = {
            "model": model_name,
            "feature_version": feature_version,
            "params_version": params_version,
            "params": model_params,
            "cv_auc_mean": float(results["roc_auc"].mean()),
            "cv_auc_std": float(results["roc_auc"].std(ddof=1)),
            "oof_auc": float(oof_auc),
        }
        if early_stopping_rounds:
            metadata["early_stopping_rounds"] = early_stopping_rounds
            metadata["best_round_by_fold"] = results["best_round"].tolist()
        if fold_scale_pos_weights:
            metadata["scale_pos_weight_by_fold"] = fold_scale_pos_weights
        (evaluation_dir / f"{model_name}_meta.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
    print(f"OOF ROC AUC:  {oof_auc:.6f}")
    print(f"Saved {model_name} fold models, CV results, and OOF predictions.")
