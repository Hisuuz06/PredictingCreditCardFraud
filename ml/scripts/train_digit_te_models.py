"""Train 5-fold Standalone LightGBM, XGBoost, and CatBoost on Digit-TE features.

Computes DigitTEEncoder once per fold (strictly fit on train fold, inner-OOF for
training TE) and trains all three tree families with early stopping.

Run from the project root:
    .\\.venv\\Scripts\\python.exe -m ml.scripts.train_digit_te_models
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from lightgbm import LGBMClassifier, early_stopping
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from features import feature_config as cfg
from features.digit_te import DigitTEEncoder

TRAIN_PATH = ROOT / "data" / "raw" / "train.csv"
TEST_PATH = ROOT / "data" / "raw" / "test.csv"
FOLDS_PATH = ROOT / "validation" / "folds.csv"
SAMPLE_PATH = ROOT / "data" / "raw" / "sample_submission.csv"
OOF_DIR = ROOT / "predictions" / "oof" / "digit_te_trees"
TEST_DIR = ROOT / "predictions" / "test" / "digit_te_trees"
EVAL_PATH = ROOT / "evaluation" / "digit_te_trees_results.json"
N_FOLDS = 5


def _prepare_tree_frames(
    tr_raw: pd.DataFrame,
    va_raw: pd.DataFrame,
    te_raw: pd.DataFrame,
    tr_te: pd.DataFrame,
    va_te: pd.DataFrame,
    te_te: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    base_cols = cfg.NUM_COLS + cfg.CAT_COLS + cfg.BOOL_COLS
    x_tr = pd.concat([tr_raw[base_cols].reset_index(drop=True), tr_te.reset_index(drop=True)], axis=1)
    x_va = pd.concat([va_raw[base_cols].reset_index(drop=True), va_te.reset_index(drop=True)], axis=1)
    x_te = pd.concat([te_raw[base_cols].reset_index(drop=True), te_te.reset_index(drop=True)], axis=1)

    for c in cfg.BOOL_COLS:
        x_tr[c] = x_tr[c].astype(np.int8)
        x_va[c] = x_va[c].astype(np.int8)
        x_te[c] = x_te[c].astype(np.int8)

    for c in cfg.CAT_COLS:
        cats = sorted(x_tr[c].dropna().unique())
        x_tr[c] = pd.Categorical(x_tr[c], categories=cats)
        x_va[c] = pd.Categorical(x_va[c], categories=cats)
        x_te[c] = pd.Categorical(x_te[c], categories=cats)

    return x_tr, x_va, x_te, list(cfg.CAT_COLS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["lightgbm", "xgboost", "catboost"],
        choices=["lightgbm", "xgboost", "catboost"],
    )
    args = parser.parse_args()
    selected = tuple(f"{m}_digit_te" for m in args.models)

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    folds_df = pd.read_csv(FOLDS_PATH)
    sample = pd.read_csv(SAMPLE_PATH)

    data = train.merge(folds_df[["id", "fold"]], on="id", how="left", validate="one_to_one", sort=False)
    test_aligned = test.set_index("id").loc[sample["id"]].reset_index()

    y_all = data[cfg.TARGET].to_numpy(dtype=np.int32)
    folds = data["fold"].to_numpy(dtype=int)

    oof_preds = {m: np.zeros(len(data), dtype=np.float64) for m in selected}
    test_preds = {m: np.zeros(len(test_aligned), dtype=np.float64) for m in selected}
    fold_scores: dict[str, list[float]] = {m: [] for m in selected}

    for fold in range(N_FOLDS):
        tr_mask = folds != fold
        va_mask = folds == fold

        tr_df = data.loc[tr_mask].reset_index(drop=True)
        va_df = data.loc[va_mask].reset_index(drop=True)
        y_tr, y_va = y_all[tr_mask], y_all[va_mask]

        enc = DigitTEEncoder(smoothing=20.0, n_inner_splits=5, seed=42 + fold)
        enc.fit(tr_df, y_tr)
        x_tr, x_va, x_te, cat_cols = _prepare_tree_frames(
            tr_df,
            va_df,
            test_aligned,
            enc.transform(tr_df, is_train=True),
            enc.transform(va_df, is_train=False),
            enc.transform(test_aligned, is_train=False),
        )

        if "lightgbm" in args.models:
            lgb = LGBMClassifier(
                objective="binary",
                n_estimators=4000,
                num_leaves=6,
                learning_rate=0.025,
                colsample_bytree=0.3,
                subsample=0.8,
                subsample_freq=1,
                min_child_samples=150,
                max_bin=512,
                reg_lambda=10.0,
                metric="auc",
                n_jobs=-1,
                random_state=42,
                verbosity=-1,
            )
            lgb.fit(
                x_tr,
                y_tr,
                eval_set=[(x_va, y_va)],
                eval_metric="auc",
                callbacks=[early_stopping(120, verbose=False)],
            )
            p_va = lgb.predict_proba(x_va)[:, 1]
            p_te = lgb.predict_proba(x_te)[:, 1]
            oof_preds["lightgbm_digit_te"][va_mask] = p_va
            test_preds["lightgbm_digit_te"] += p_te / N_FOLDS
            auc = float(roc_auc_score(y_va, p_va))
            fold_scores["lightgbm_digit_te"].append(auc)
            print(f"Fold {fold} | lightgbm_digit_te={auc:.6f} (iter={lgb.best_iteration_})", flush=True)

        if "xgboost" in args.models:
            xgb = XGBClassifier(
                objective="binary:logistic",
                eval_metric="auc",
                tree_method="hist",
                enable_categorical=True,
                n_estimators=4000,
                max_depth=3,
                learning_rate=0.025,
                colsample_bytree=0.3,
                subsample=0.8,
                min_child_weight=30,
                max_bin=512,
                reg_lambda=10.0,
                early_stopping_rounds=120,
                n_jobs=-1,
                random_state=42,
            )
            xgb.fit(
                x_tr,
                y_tr,
                eval_set=[(x_va, y_va)],
                verbose=False,
            )
            p_va = xgb.predict_proba(x_va)[:, 1]
            p_te = xgb.predict_proba(x_te)[:, 1]
            oof_preds["xgboost_digit_te"][va_mask] = p_va
            test_preds["xgboost_digit_te"] += p_te / N_FOLDS
            auc = float(roc_auc_score(y_va, p_va))
            fold_scores["xgboost_digit_te"].append(auc)
            print(f"Fold {fold} | xgboost_digit_te ={auc:.6f} (iter={xgb.best_iteration})", flush=True)

        if "catboost" in args.models:
            x_tr_cb, x_va_cb, x_te_cb = x_tr.copy(), x_va.copy(), x_te.copy()
            for c in cat_cols:
                x_tr_cb[c] = x_tr_cb[c].astype(object).fillna("__UNKNOWN__")
                x_va_cb[c] = x_va_cb[c].astype(object).fillna("__UNKNOWN__")
                x_te_cb[c] = x_te_cb[c].astype(object).fillna("__UNKNOWN__")
            cb = CatBoostClassifier(
                iterations=4000,
                depth=3,
                learning_rate=0.04,
                l2_leaf_reg=8.0,
                loss_function="Logloss",
                eval_metric="AUC",
                random_seed=42,
                verbose=False,
                allow_writing_files=False,
            )
            cb.fit(
                Pool(x_tr_cb, y_tr, cat_features=cat_cols),
                eval_set=Pool(x_va_cb, y_va, cat_features=cat_cols),
                early_stopping_rounds=120,
            )
            p_va = cb.predict_proba(Pool(x_va_cb, cat_features=cat_cols))[:, 1]
            p_te = cb.predict_proba(Pool(x_te_cb, cat_features=cat_cols))[:, 1]
            oof_preds["catboost_digit_te"][va_mask] = p_va
            test_preds["catboost_digit_te"] += p_te / N_FOLDS
            auc = float(roc_auc_score(y_va, p_va))
            fold_scores["catboost_digit_te"].append(auc)
            print(f"Fold {fold} | catboost_digit_te={auc:.6f} (iter={cb.get_best_iteration()})", flush=True)

    OOF_DIR.mkdir(parents=True, exist_ok=True)
    TEST_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_PATH.parent.mkdir(parents=True, exist_ok=True)

    summary = {}
    print("\n=== DIGIT-TE TREES 5-FOLD SUMMARY ===", flush=True)
    for m in selected:
        mean_auc = float(np.mean(fold_scores[m]))
        std_auc = float(np.std(fold_scores[m], ddof=1))
        oof_auc = float(roc_auc_score(y_all, oof_preds[m]))
        summary[m] = {
            "cv_mean": round(mean_auc, 6),
            "cv_std": round(std_auc, 6),
            "oof_auc": round(oof_auc, 6),
            "folds": [round(x, 6) for x in fold_scores[m]],
        }
        print(f"  {m:20s} | CV={mean_auc:.6f} ± {std_auc:.6f} | OOF={oof_auc:.6f}", flush=True)

        pd.DataFrame(
            {
                "id": data["id"],
                "fold": folds,
                "y_true": y_all,
                "oof_prediction": oof_preds[m],
            }
        ).to_csv(OOF_DIR / f"{m}_oof.csv", index=False)

        pd.DataFrame({"id": sample["id"], "prediction": test_preds[m]}).to_csv(
            TEST_DIR / f"{m}_test.csv", index=False
        )

    with open(EVAL_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
