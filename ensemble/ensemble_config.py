from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ModelPredictionSpec:
    name: str
    oof_path: Path
    test_path: Path


MODEL_SPECS: tuple[ModelPredictionSpec, ...] = (
    ModelPredictionSpec(
        name="glm_digit_te",
        oof_path=ROOT / "predictions" / "oof" / "glm_digit_te.csv",
        test_path=ROOT / "predictions" / "test" / "glm_digit_te.csv",
    ),
    ModelPredictionSpec(
        name="xgboost_digit_te",
        oof_path=ROOT / "predictions" / "oof" / "digit_te_trees" / "xgboost_digit_te_oof.csv",
        test_path=ROOT / "predictions" / "test" / "digit_te_trees" / "xgboost_digit_te_test.csv",
    ),
    ModelPredictionSpec(
        name="catboost_digit_te",
        oof_path=ROOT / "predictions" / "oof" / "digit_te_trees" / "catboost_digit_te_oof.csv",
        test_path=ROOT / "predictions" / "test" / "digit_te_trees" / "catboost_digit_te_test.csv",
    ),
    ModelPredictionSpec(
        name="lightgbm_digit_te",
        oof_path=ROOT / "predictions" / "oof" / "digit_te_trees" / "lightgbm_digit_te_oof.csv",
        test_path=ROOT / "predictions" / "test" / "digit_te_trees" / "lightgbm_digit_te_test.csv",
    ),
    ModelPredictionSpec(
        name="tabresnet_digit_te",
        oof_path=ROOT / "predictions" / "oof" / "dl_tabresnet_digit_te" / "mlp_oof.csv",
        test_path=ROOT / "predictions" / "test" / "dl_tabresnet_digit_te" / "mlp_test.csv",
    ),
    ModelPredictionSpec(
        name="xgboost_v1_p9",
        oof_path=ROOT / "predictions" / "oof" / "ml_feature_param" / "ml_feature_v1_params_v9" / "xgboost_oof.csv",
        test_path=ROOT / "predictions" / "test" / "ml_feature_param" / "ml_feature_v1_params_v9" / "xgboost_test.csv",
    ),
)

SAMPLE_SUBMISSION_PATH = ROOT / "data" / "raw" / "sample_submission.csv"
ENSEMBLE_OOF_PATH = ROOT / "predictions" / "oof" / "ensemble_oof.csv"
ENSEMBLE_TEST_PATH = ROOT / "predictions" / "test" / "ensemble_test.csv"
FINAL_SUBMISSION_PATH = ROOT / "submissions" / "submission_final.csv"
ENSEMBLE_RESULTS_PATH = ROOT / "evaluation" / "ensemble_results.json"
