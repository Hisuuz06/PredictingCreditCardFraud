"""Train 5-fold Logistic GLM on Digit-TE log-odds + Quantile-transformed numeric features.

Run from the project root:
    .\\.venv\\Scripts\\python.exe -m ml.scripts.train_glm_digit_te
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, SplineTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from features import feature_config as cfg
from features.digit_te import DigitTEEncoder

TRAIN_PATH = ROOT / "data" / "raw" / "train.csv"
TEST_PATH = ROOT / "data" / "raw" / "test.csv"
FOLDS_PATH = ROOT / "validation" / "folds.csv"
OOF_OUT = ROOT / "predictions" / "oof" / "glm_digit_te.csv"
TEST_OUT = ROOT / "predictions" / "test" / "glm_digit_te.csv"
EVAL_OUT = ROOT / "evaluation" / "glm_digit_te_results.json"
SUB_OUT = ROOT / "submissions" / "submission_glm_digit_te.csv"
N_FOLDS = 5


def main() -> None:
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    folds_df = pd.read_csv(FOLDS_PATH)
    sample = pd.read_csv(ROOT / "data" / "raw" / "sample_submission.csv")

    data = train.merge(folds_df[["id", "fold"]], on="id", how="left", validate="one_to_one", sort=False)
    test_aligned = test.set_index("id").loc[sample["id"]].reset_index()

    y_all = data[cfg.TARGET].to_numpy(dtype=np.int32)
    folds = data["fold"].to_numpy(dtype=int)

    oof_logits = np.zeros(len(data), dtype=np.float64)
    oof_probs = np.zeros(len(data), dtype=np.float64)
    test_logits = np.zeros(len(test_aligned), dtype=np.float64)
    fold_aucs: list[dict[str, float | int]] = []

    raw_base_cols = cfg.NUM_COLS + cfg.CAT_COLS + cfg.BOOL_COLS

    for fold in range(N_FOLDS):
        tr_mask = folds != fold
        va_mask = folds == fold

        tr_df = data.loc[tr_mask].reset_index(drop=True)
        va_df = data.loc[va_mask].reset_index(drop=True)
        y_tr = y_all[tr_mask]
        y_va = y_all[va_mask]

        digit_enc = DigitTEEncoder(smoothing=20.0, n_inner_splits=5, seed=42 + fold)
        digit_enc.fit(tr_df, y_tr)

        te_tr = digit_enc.transform(tr_df, is_train=True)
        te_va = digit_enc.transform(va_df, is_train=False)
        te_test = digit_enc.transform(test_aligned, is_train=False)

        te_cols = list(te_tr.columns)
        x_tr = pd.concat([tr_df[raw_base_cols].reset_index(drop=True), te_tr], axis=1)
        x_va = pd.concat([va_df[raw_base_cols].reset_index(drop=True), te_va], axis=1)
        x_te = pd.concat([test_aligned[raw_base_cols].reset_index(drop=True), te_test], axis=1)

        for c in cfg.BOOL_COLS:
            x_tr[c] = x_tr[c].astype(np.float32)
            x_va[c] = x_va[c].astype(np.float32)
            x_te[c] = x_te[c].astype(np.float32)

        other_num = [c for c in cfg.NUM_COLS if c not in cfg.SPLINE_COLS]
        pre = ColumnTransformer(
            transformers=[
                (
                    "spl",
                    make_pipeline(SplineTransformer(n_knots=8, degree=3), StandardScaler()),
                    cfg.SPLINE_COLS,
                ),
                (
                    "qnum",
                    QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=42),
                    other_num,
                ),
                ("cat", OneHotEncoder(handle_unknown="ignore"), cfg.CAT_COLS),
                ("bool", "passthrough", cfg.BOOL_COLS),
                ("te", StandardScaler(), te_cols),
            ],
            remainder="drop",
        )

        clf = LogisticRegression(C=0.2, max_iter=1000, solver="lbfgs", random_state=42)
        pipe = make_pipeline(pre, clf)
        pipe.fit(x_tr, y_tr)

        va_logit = pipe.decision_function(x_va)
        va_prob = expit(va_logit)
        te_logit = pipe.decision_function(x_te)

        oof_logits[va_mask] = va_logit
        oof_probs[va_mask] = va_prob
        test_logits += te_logit / N_FOLDS

        auc = float(roc_auc_score(y_va, va_prob))
        fold_aucs.append({"fold": fold, "roc_auc": auc})
        print(f"[glm_digit_te] Fold {fold}: ROC AUC={auc:.6f} (n_te_cols={len(te_cols)})", flush=True)

    test_probs = expit(test_logits)
    mean_auc = float(np.mean([r["roc_auc"] for r in fold_aucs]))
    std_auc = float(np.std([r["roc_auc"] for r in fold_aucs], ddof=1))
    oof_auc = float(roc_auc_score(y_all, oof_probs))
    print(f"\n[glm_digit_te] Mean CV={mean_auc:.6f} ± {std_auc:.6f} | OOF={oof_auc:.6f}", flush=True)

    OOF_OUT.parent.mkdir(parents=True, exist_ok=True)
    TEST_OUT.parent.mkdir(parents=True, exist_ok=True)
    EVAL_OUT.parent.mkdir(parents=True, exist_ok=True)
    SUB_OUT.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        {
            "id": data["id"],
            "fold": folds,
            "y_true": y_all,
            "oof_prediction": oof_probs,
            "oof_logit": oof_logits,
        }
    ).to_csv(OOF_OUT, index=False)

    pd.DataFrame(
        {
            "id": sample["id"],
            "prediction": test_probs,
            "pred_logit": test_logits,
        }
    ).to_csv(TEST_OUT, index=False)

    sub = sample.copy()
    sub["is_fraud"] = test_probs
    sub.to_csv(SUB_OUT, index=False)

    with open(EVAL_OUT, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model": "LogisticGLM_DigitTE",
                "cv_mean": round(mean_auc, 6),
                "cv_std": round(std_auc, 6),
                "oof_auc": round(oof_auc, 6),
                "folds": fold_aucs,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
