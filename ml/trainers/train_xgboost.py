from __future__ import annotations

import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from xgboost.callback import EarlyStopping

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.model_configs import DEFAULT_PARAMS_VERSION, get_model_params
from ml.trainers.cv_training import train_cross_validation
from ml.estimators.xgboost_model import build_model


def _category_frames(
    X_train: pd.DataFrame,
    X_validation: pd.DataFrame,
    categorical_columns: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    X_train = X_train.copy()
    X_validation = X_validation.copy()
    for column in categorical_columns:
        X_train[column] = X_train[column].astype("category")
        categories = X_train[column].cat.categories
        X_validation[column] = pd.Categorical(
            X_validation[column],
            categories=categories,
        )
    return X_train, X_validation


def _model_factory(
    _X_train: pd.DataFrame,
    y_train: pd.Series,
    _categorical_columns: list[str],
    **params,
) -> XGBClassifier:
    positive_count = int((y_train == 1).sum())
    negative_count = int((y_train == 0).sum())
    if positive_count == 0:
        raise ValueError("Training fold must contain positive fraud examples.")
    local_params = dict(params)
    spw = local_params.pop("scale_pos_weight", negative_count / positive_count)
    return build_model(scale_pos_weight=spw, **local_params)


def _fit_predict(
    model: XGBClassifier,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    categorical_columns: list[str],
    *,
    early_stopping_rounds: int = 0,
) -> np.ndarray:
    X_train, X_validation = _category_frames(
        X_train,
        X_validation,
        categorical_columns,
    )
    fit_options = {}
    if early_stopping_rounds:
        model.set_params(callbacks=[EarlyStopping(
            rounds=early_stopping_rounds, metric_name="auc", maximize=True, save_best=True
        )])
        fit_options = {"eval_set": [(X_validation, y_validation)], "verbose": False}
    elif model.get_params().get("early_stopping_rounds"):
        fit_options = {"eval_set": [(X_validation, y_validation)], "verbose": False}
    model.fit(X_train, y_train, **fit_options)
    return model.predict_proba(X_validation)[:, 1]


def _save_model(model: XGBClassifier, path: Path) -> None:
    model.save_model(str(path))


def train_xgboost(
    feature_columns: list[str] | None = None,
    *,
    feature_version: str | None = None,
    params_version: str = DEFAULT_PARAMS_VERSION,
    early_stopping_rounds: int = 0,
) -> None:
    if feature_columns is None:
        columns = pd.read_csv(ROOT / "data" / "raw" / "train.csv", nrows=0).columns
        feature_columns = [column for column in columns if column not in {"id", "is_fraud"}]
    params = get_model_params("xgboost", params_version)
    train_cross_validation(
        model_name="xgboost",
        model_extension="json",
        feature_columns=feature_columns,
        model_factory=partial(_model_factory, **params),
        fit_predict=partial(_fit_predict, early_stopping_rounds=early_stopping_rounds),
        save_model=_save_model,
        feature_version=feature_version,
        params_version=params_version,
        model_params=params,
        early_stopping_rounds=early_stopping_rounds,
    )


if __name__ == "__main__":
    train_xgboost()
