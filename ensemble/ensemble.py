"""Evaluate OOF blends (prob, rank, probit, logit stacking) and build submission_final.csv.

Run from the project root:
    .\\.venv\\Scripts\\python.exe -m ensemble.ensemble
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logit
from scipy.stats import norm, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ensemble.ensemble_config import (
    ENSEMBLE_OOF_PATH,
    ENSEMBLE_RESULTS_PATH,
    ENSEMBLE_TEST_PATH,
    FINAL_SUBMISSION_PATH,
    MODEL_SPECS,
    SAMPLE_SUBMISSION_PATH,
    ModelPredictionSpec,
)


def _load_oof_matrix(
    specs: tuple[ModelPredictionSpec, ...],
) -> tuple[pd.Series, pd.Series, pd.Series, pd.DataFrame]:
    base_ids: pd.Series | None = None
    base_folds: pd.Series | None = None
    base_y: pd.Series | None = None
    oof_cols: dict[str, np.ndarray] = {}

    for spec in specs:
        if not spec.oof_path.is_file():
            raise FileNotFoundError(f"Missing OOF file for {spec.name}: {spec.oof_path}")
        df = pd.read_csv(spec.oof_path)
        required = {"id", "fold", "y_true", "oof_prediction"}
        if not required.issubset(df.columns):
            raise ValueError(f"{spec.oof_path} missing required columns {required}")
        df = df.sort_values("id").reset_index(drop=True)
        if df["id"].duplicated().any():
            raise ValueError(f"Duplicate IDs found in {spec.oof_path}")

        preds = df["oof_prediction"].to_numpy(dtype=np.float64)
        if not np.isfinite(preds).all() or ((preds < 0) | (preds > 1)).any():
            raise ValueError(f"Invalid OOF probabilities in {spec.oof_path}")

        if base_ids is None:
            base_ids = df["id"]
            base_folds = df["fold"].astype(int)
            base_y = df["y_true"].astype(int)
        else:
            if not df["id"].equals(base_ids):
                raise ValueError(f"IDs in {spec.oof_path} do not match {specs[0].oof_path}")
            if not df["fold"].astype(int).equals(base_folds):
                raise ValueError(f"Folds in {spec.oof_path} do not match {specs[0].oof_path}")
            if not df["y_true"].astype(int).equals(base_y):
                raise ValueError(f"y_true in {spec.oof_path} do not match {specs[0].oof_path}")

        oof_cols[spec.name] = preds

    assert base_ids is not None and base_folds is not None and base_y is not None
    return base_ids, base_folds, base_y, pd.DataFrame(oof_cols)


def _load_test_matrix(
    specs: tuple[ModelPredictionSpec, ...],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    sample = pd.read_csv(SAMPLE_SUBMISSION_PATH)
    if list(sample.columns) != ["id", "is_fraud"] or sample["id"].duplicated().any():
        raise ValueError("Invalid sample_submission.csv")

    test_cols: dict[str, np.ndarray] = {}
    for spec in specs:
        if not spec.test_path.is_file():
            raise FileNotFoundError(f"Missing test file for {spec.name}: {spec.test_path}")
        df = pd.read_csv(spec.test_path)
        if not {"id", "prediction"}.issubset(df.columns):
            raise ValueError(f"{spec.test_path} must contain id, prediction")
        if df["id"].duplicated().any() or set(df["id"]) != set(sample["id"]):
            raise ValueError(f"Test IDs mismatch in {spec.test_path}")

        aligned = df.set_index("id").loc[sample["id"], "prediction"].to_numpy(dtype=np.float64)
        if not np.isfinite(aligned).all() or ((aligned < 0) | (aligned > 1)).any():
            raise ValueError(f"Invalid test probabilities in {spec.test_path}")
        test_cols[spec.name] = aligned

    return sample, pd.DataFrame(test_cols)


def _to_rank_matrix(df: pd.DataFrame) -> np.ndarray:
    return np.column_stack(
        [rankdata(df[col].to_numpy(), method="average") / len(df) for col in df.columns]
    )


def _to_probit_matrix(df: pd.DataFrame) -> np.ndarray:
    eps = 1e-6
    return norm.ppf(np.clip(df.to_numpy(dtype=np.float64), eps, 1.0 - eps))


def _fold_cv_stats(y_true: np.ndarray, folds: np.ndarray, preds: np.ndarray) -> tuple[float, float, float]:
    fold_aucs = [
        float(roc_auc_score(y_true[folds == f], preds[folds == f]))
        for f in sorted(np.unique(folds))
    ]
    return float(np.mean(fold_aucs)), float(np.std(fold_aucs, ddof=1)), float(roc_auc_score(y_true, preds))


def _optimize_weights(
    matrix: np.ndarray,
    y_true: np.ndarray,
    *,
    is_probability: bool = True,
) -> np.ndarray:
    n_models = matrix.shape[1]
    init_w = np.full(n_models, 1.0 / n_models, dtype=np.float64)

    if is_probability:
        eps = 1e-7
        clipped = np.clip(matrix, eps, 1.0 - eps)

        def neg_logloss(weights: np.ndarray) -> float:
            blend = np.clip(clipped @ weights, eps, 1.0 - eps)
            return float(-np.mean(y_true * np.log(blend) + (1 - y_true) * np.log(1 - blend)))
    else:
        # Probit space -> convert via norm.cdf for smooth log-loss initialization
        def neg_logloss(weights: np.ndarray) -> float:
            blend = np.clip(norm.cdf(matrix @ weights), 1e-7, 1.0 - 1e-7)
            return float(-np.mean(y_true * np.log(blend) + (1 - y_true) * np.log(1 - blend)))

    slsqp = minimize(
        neg_logloss,
        init_w,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_models,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    start_w = slsqp.x if slsqp.success else init_w
    start_w = np.maximum(start_w, 0.0)
    start_w /= start_w.sum()

    # Fast AUC optimization on a 200k stratified subset, then verify on full OOF
    if len(y_true) > 200_000:
        sss = StratifiedShuffleSplit(n_splits=1, train_size=200_000, random_state=42)
        sub_idx, _ = next(sss.split(matrix, y_true))
        m_sub, y_sub = matrix[sub_idx], y_true[sub_idx]
    else:
        m_sub, y_sub = matrix, y_true

    def neg_auc_sub(raw_w: np.ndarray) -> float:
        w = np.maximum(raw_w, 0.0)
        if w.sum() == 0:
            return 0.0
        w /= w.sum()
        return float(-roc_auc_score(y_sub, m_sub @ w))

    best_w = start_w
    best_auc = float(roc_auc_score(y_true, matrix @ best_w))
    for seed_w in (start_w, init_w):
        res = minimize(neg_auc_sub, seed_w, method="Nelder-Mead", options={"maxiter": 250})
        cand = np.maximum(res.x, 0.0)
        if cand.sum() > 0:
            cand /= cand.sum()
            cand_auc = float(roc_auc_score(y_true, matrix @ cand))
            if cand_auc > best_auc:
                best_auc = cand_auc
                best_w = cand
    return best_w


def _stacking_logit_lr(
    oof_prob: np.ndarray,
    test_prob: np.ndarray,
    y_true: np.ndarray,
    folds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eps = 1e-6
    x_oof = logit(np.clip(oof_prob, eps, 1.0 - eps))
    x_test = logit(np.clip(test_prob, eps, 1.0 - eps))

    fold_ids = sorted(np.unique(folds))
    oof_stack = np.zeros(len(y_true), dtype=np.float64)
    test_stack = np.zeros(len(test_prob), dtype=np.float64)
    coefs = np.zeros(oof_prob.shape[1], dtype=np.float64)

    for f in fold_ids:
        tr, va = folds != f, folds == f
        meta = LogisticRegression(C=1.0, max_iter=1000)
        meta.fit(x_oof[tr], y_true[tr])
        oof_stack[va] = meta.predict_proba(x_oof[va])[:, 1]
        test_stack += meta.predict_proba(x_test)[:, 1] / len(fold_ids)
        coefs += meta.coef_[0] / len(fold_ids)

    pos = np.maximum(coefs, 0.0)
    norm_w = pos / pos.sum() if pos.sum() > 0 else np.full(oof_prob.shape[1], 1.0 / oof_prob.shape[1])
    return norm_w, oof_stack, test_stack


def main() -> None:
    ids, folds_s, y_s, oof_df = _load_oof_matrix(MODEL_SPECS)
    sample, test_df = _load_test_matrix(MODEL_SPECS)
    y_true = y_s.to_numpy()
    folds = folds_s.to_numpy()
    model_names = list(oof_df.columns)

    print("=== INDIVIDUAL MODEL PERFORMANCE (5-FOLD) ===", flush=True)
    individual_summary: dict[str, dict[str, float]] = {}
    for name in model_names:
        mean_auc, std_auc, oof_auc = _fold_cv_stats(y_true, folds, oof_df[name].to_numpy())
        individual_summary[name] = {
            "cv_mean": round(mean_auc, 6),
            "cv_std": round(std_auc, 6),
            "oof_auc": round(oof_auc, 6),
        }
        print(f"  {name:20s} | CV={mean_auc:.6f} ± {std_auc:.6f} | OOF={oof_auc:.6f}", flush=True)

    print("\n=== OOF PREDICTION CORRELATION ===", flush=True)
    print(oof_df.corr().round(4).to_string(), flush=True)

    oof_prob_mat = oof_df.to_numpy()
    test_prob_mat = test_df.to_numpy()
    oof_rank_mat = _to_rank_matrix(oof_df)
    test_rank_mat = _to_rank_matrix(test_df)
    oof_probit_mat = _to_probit_matrix(oof_df)
    test_probit_mat = _to_probit_matrix(test_df)

    equal_w = np.full(len(model_names), 1.0 / len(model_names))
    opt_prob_w = _optimize_weights(oof_prob_mat, y_true, is_probability=True)
    opt_rank_w = _optimize_weights(oof_rank_mat, y_true, is_probability=True)
    opt_probit_w = _optimize_weights(oof_probit_mat, y_true, is_probability=False)
    stack_w, stack_oof, stack_test = _stacking_logit_lr(oof_prob_mat, test_prob_mat, y_true, folds)

    candidates = [
        ("equal_prob_avg", equal_w, oof_prob_mat @ equal_w, test_prob_mat @ equal_w),
        ("equal_rank_avg", equal_w, oof_rank_mat @ equal_w, test_rank_mat @ equal_w),
        ("equal_probit_avg", equal_w, norm.cdf(oof_probit_mat @ equal_w), norm.cdf(test_probit_mat @ equal_w)),
        ("weighted_prob_avg", opt_prob_w, oof_prob_mat @ opt_prob_w, test_prob_mat @ opt_prob_w),
        ("weighted_rank_avg", opt_rank_w, oof_rank_mat @ opt_rank_w, test_rank_mat @ opt_rank_w),
        ("weighted_probit_avg", opt_probit_w, norm.cdf(oof_probit_mat @ opt_probit_w), norm.cdf(test_probit_mat @ opt_probit_w)),
        ("stacking_logit_lr", stack_w, stack_oof, stack_test),
    ]

    print("\n=== ENSEMBLE CANDIDATES (OOF CV) ===", flush=True)
    best_name = ""
    best_score = -1.0
    best_weights = equal_w
    best_oof = np.zeros_like(y_true, dtype=np.float64)
    best_test = np.zeros(len(sample), dtype=np.float64)
    candidate_summary: dict[str, dict[str, object]] = {}

    for method_name, weights, oof_blend, test_blend in candidates:
        mean_auc, std_auc, oof_auc = _fold_cv_stats(y_true, folds, oof_blend)
        weight_map = {m: round(float(w), 4) for m, w in zip(model_names, weights)}
        candidate_summary[method_name] = {
            "cv_mean": round(mean_auc, 6),
            "cv_std": round(std_auc, 6),
            "oof_auc": round(oof_auc, 6),
            "weights": weight_map,
        }
        print(f"  {method_name:20s} | CV={mean_auc:.6f} ± {std_auc:.6f} | OOF={oof_auc:.6f} | w={weight_map}", flush=True)
        if oof_auc > best_score:
            best_score = oof_auc
            best_name = method_name
            best_weights = weights
            best_oof = oof_blend
            best_test = test_blend

    best_test = np.clip(best_test, 0.0, 1.0)
    if not np.isfinite(best_test).all() or ((best_test < 0) | (best_test > 1)).any():
        raise ValueError("Final ensemble test predictions contain invalid values.")

    ENSEMBLE_OOF_PATH.parent.mkdir(parents=True, exist_ok=True)
    ENSEMBLE_TEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    FINAL_SUBMISSION_PATH.parent.mkdir(parents=True, exist_ok=True)
    ENSEMBLE_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        {"id": ids, "fold": folds, "y_true": y_true, "oof_prediction": best_oof}
    ).to_csv(ENSEMBLE_OOF_PATH, index=False)
    pd.DataFrame({"id": sample["id"], "prediction": best_test}).to_csv(
        ENSEMBLE_TEST_PATH, index=False
    )

    submission = sample.copy()
    submission["is_fraud"] = best_test
    assert list(submission.columns) == ["id", "is_fraud"]
    assert len(submission) == len(sample)
    assert submission["id"].equals(sample["id"])
    assert not submission.isna().any().any()
    submission.to_csv(FINAL_SUBMISSION_PATH, index=False)

    results_payload = {
        "individual_models": individual_summary,
        "ensemble_candidates": candidate_summary,
        "selected_method": best_name,
        "selected_weights": {m: round(float(w), 4) for m, w in zip(model_names, best_weights)},
        "selected_oof_auc": round(best_score, 6),
    }
    with open(ENSEMBLE_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results_payload, f, ensure_ascii=False, indent=2)

    print(f"\nSelected: {best_name} | OOF AUC={best_score:.6f}", flush=True)
    print(f"Saved OOF       : {ENSEMBLE_OOF_PATH}", flush=True)
    print(f"Saved Test      : {ENSEMBLE_TEST_PATH}", flush=True)
    print(f"Saved Submission: {FINAL_SUBMISSION_PATH} ({len(submission):,} rows)", flush=True)


if __name__ == "__main__":
    main()
