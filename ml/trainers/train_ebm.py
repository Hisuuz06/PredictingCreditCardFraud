"""Train an Explainable Boosting Machine on the shared CV folds."""

import joblib

from ml.model_configs import get_model_params
from ml.trainers.cv_training import train_cross_validation


def train_ebm(
    feature_columns: list[str],
    *,
    feature_version: str,
    params_version: str = "ebm_interactions_5",
) -> None:
    from interpret.glassbox import ExplainableBoostingClassifier

    params = get_model_params("ebm", params_version)

    def build_model(X_train, _y_train, categorical_columns):
        feature_types = [
            "nominal" if column in categorical_columns else "continuous"
            for column in X_train.columns
        ]
        return ExplainableBoostingClassifier(feature_types=feature_types, **params)

    def fit_predict(model, X_train, y_train, X_validation, _y_validation, _categorical_columns):
        model.fit(X_train, y_train)
        return model.predict_proba(X_validation)[:, 1]

    train_cross_validation(
        model_name="ebm",
        model_extension="joblib",
        feature_columns=feature_columns,
        model_factory=build_model,
        fit_predict=fit_predict,
        save_model=joblib.dump,
        feature_version=feature_version,
        params_version=params_version,
        model_params=params,
    )
