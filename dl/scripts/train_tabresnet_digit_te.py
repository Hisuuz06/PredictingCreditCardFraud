"""Train 5-fold Wide&Deep Periodic TabResNet with Gaussian Noise on Digit-TE features.

Run from the project root:
    .\\.venv\\Scripts\\python.exe -m dl.scripts.train_tabresnet_digit_te
"""

from __future__ import annotations

import copy
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, SplineTransformer, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dl.models.mlp_model import SmoothClipper
from features import feature_config as cfg
from features.digit_te import DigitTEEncoder

TRAIN_PATH = ROOT / "data" / "raw" / "train.csv"
TEST_PATH = ROOT / "data" / "raw" / "test.csv"
FOLDS_PATH = ROOT / "validation" / "folds.csv"
SAMPLE_PATH = ROOT / "data" / "raw" / "sample_submission.csv"
OOF_PATH = ROOT / "predictions" / "oof" / "dl_tabresnet_digit_te" / "mlp_oof.csv"
TEST_PATH_OUT = ROOT / "predictions" / "test" / "dl_tabresnet_digit_te" / "mlp_test.csv"
SUB_PATH = ROOT / "submissions" / "dl_tabresnet_digit_te" / "submission_mlp.csv"
EVAL_PATH = ROOT / "evaluation" / "dl_tabresnet_digit_te" / "mlp_results.json"

N_FOLDS = 5
EPOCHS = 6
BATCH_SIZE = 2048
LR = 1.5e-3
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PeriodicEmbedding(nn.Module):
    def __init__(self, num_features: int, n_bins: int = 8, sigma: float = 0.1) -> None:
        super().__init__()
        self.freqs = nn.Parameter(torch.randn(num_features, n_bins) * sigma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        angles = 2.0 * math.pi * x.unsqueeze(-1) * self.freqs.unsqueeze(0)
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1).flatten(1)


class TabResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class WideDeepPeriodicTabResNet(nn.Module):
    def __init__(
        self,
        num_numeric: int,
        total_dim: int,
        *,
        n_bins: int = 8,
        hidden_dim: int = 192,
        n_blocks: int = 2,
        dropout: float = 0.25,
        noise_std: float = 0.05,
    ) -> None:
        super().__init__()
        self.num_numeric = num_numeric
        self.noise_std = noise_std
        self.periodic = PeriodicEmbedding(num_numeric, n_bins=n_bins, sigma=0.1)
        deep_in_dim = total_dim + num_numeric * 2 * n_bins

        self.wide = nn.Linear(total_dim, 1)
        self.in_proj = nn.Sequential(
            nn.Linear(deep_in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
        )
        self.blocks = nn.Sequential(*[TabResBlock(hidden_dim, dropout=dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wide_out = self.wide(x)
        x_in = x
        if self.training and self.noise_std > 0:
            x_in = x_in + torch.randn_like(x_in) * self.noise_std
        emb = self.periodic(x_in[:, : self.num_numeric])
        h = self.in_proj(torch.cat([x_in, emb], dim=1))
        h = self.blocks(h)
        return wide_out + self.head(h)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    folds_df = pd.read_csv(FOLDS_PATH)
    sample = pd.read_csv(SAMPLE_PATH)

    data = train.merge(folds_df[["id", "fold"]], on="id", how="left", validate="one_to_one", sort=False)
    test_aligned = test.set_index("id").loc[sample["id"]].reset_index()

    y_all = data[cfg.TARGET].to_numpy(dtype=np.float32)
    folds = data["fold"].to_numpy(dtype=int)

    raw_base_cols = cfg.NUM_COLS + cfg.CAT_COLS + cfg.BOOL_COLS
    oof_preds = np.zeros(len(data), dtype=np.float64)
    test_preds = np.zeros(len(test_aligned), dtype=np.float64)
    fold_results: list[dict[str, float | int]] = []

    for fold in range(N_FOLDS):
        _set_seed(SEED + fold)
        tr_mask = folds != fold
        va_mask = folds == fold

        tr_df = data.loc[tr_mask].reset_index(drop=True)
        va_df = data.loc[va_mask].reset_index(drop=True)
        y_tr = y_all[tr_mask]
        y_va = y_all[va_mask].astype(np.int32)

        enc = DigitTEEncoder(smoothing=20.0, n_inner_splits=5, seed=SEED + fold)
        enc.fit(tr_df, y_tr.astype(np.int32))
        te_tr = enc.transform(tr_df, is_train=True)
        te_va = enc.transform(va_df, is_train=False)
        te_test = enc.transform(test_aligned, is_train=False)
        te_cols = list(te_tr.columns)

        x_tr_df = pd.concat([tr_df[raw_base_cols].reset_index(drop=True), te_tr], axis=1)
        x_va_df = pd.concat([va_df[raw_base_cols].reset_index(drop=True), te_va], axis=1)
        x_te_df = pd.concat([test_aligned[raw_base_cols].reset_index(drop=True), te_test], axis=1)

        for c in cfg.BOOL_COLS:
            x_tr_df[c] = x_tr_df[c].astype(np.float32)
            x_va_df[c] = x_va_df[c].astype(np.float32)
            x_te_df[c] = x_te_df[c].astype(np.float32)

        other_num = [c for c in cfg.NUM_COLS if c not in cfg.SPLINE_COLS]
        pre = ColumnTransformer(
            transformers=[
                (
                    "qnum",
                    make_pipeline(
                        QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=SEED),
                        SmoothClipper(4.0),
                    ),
                    other_num,
                ),
                (
                    "spl",
                    make_pipeline(SplineTransformer(n_knots=8, degree=3), StandardScaler()),
                    cfg.SPLINE_COLS,
                ),
                ("te", StandardScaler(), te_cols),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cfg.CAT_COLS),
                ("bool", "passthrough", cfg.BOOL_COLS),
            ],
            remainder="drop",
        )
        x_tr = np.asarray(pre.fit_transform(x_tr_df), dtype=np.float32).copy()
        x_va = np.asarray(pre.transform(x_va_df), dtype=np.float32).copy()
        x_te = np.asarray(pre.transform(x_te_df), dtype=np.float32).copy()

        model = WideDeepPeriodicTabResNet(
            num_numeric=len(other_num),
            total_dim=x_tr.shape[1],
            n_bins=6,
            hidden_dim=128,
            n_blocks=1,
            dropout=0.35,
            noise_std=0.10,
        ).to(DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=2e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)
        loss_fn = nn.BCEWithLogitsLoss()

        tr_loader = DataLoader(
            TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr).unsqueeze(1)),
            batch_size=BATCH_SIZE,
            shuffle=True,
        )
        va_loader = DataLoader(TensorDataset(torch.from_numpy(x_va)), batch_size=4096)
        te_loader = DataLoader(TensorDataset(torch.from_numpy(x_te)), batch_size=4096)

        best_auc, best_epoch = -1.0, 0
        best_weights = None
        best_va_preds = None

        print(f"\n[tabresnet_digit_te] FOLD {fold} | features={x_tr.shape[1]} | device={DEVICE}", flush=True)
        for epoch in range(1, EPOCHS + 1):
            model.train()
            total_loss = 0.0
            for bx, by in tr_loader:
                bx, by = bx.to(DEVICE), by.to(DEVICE)
                optimizer.zero_grad()
                loss = loss_fn(model(bx), by)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(bx)
            scheduler.step()

            model.eval()
            preds = []
            with torch.inference_mode():
                for (bx,) in va_loader:
                    preds.append(torch.sigmoid(model(bx.to(DEVICE))).cpu().numpy().ravel())
            va_preds = np.concatenate(preds)
            auc = float(roc_auc_score(y_va, va_preds))
            print(f"  Epoch {epoch:2d}/{EPOCHS} | loss={total_loss / len(tr_df):.5f} | AUC={auc:.6f}", flush=True)
            if auc > best_auc:
                best_auc, best_epoch = auc, epoch
                best_weights = copy.deepcopy(model.state_dict())
                best_va_preds = va_preds.copy()

        assert best_weights is not None and best_va_preds is not None
        oof_preds[va_mask] = best_va_preds
        fold_results.append({"fold": fold, "best_epoch": best_epoch, "roc_auc": best_auc})

        model.load_state_dict(best_weights)
        model.eval()
        t_preds = []
        with torch.inference_mode():
            for (bx,) in te_loader:
                t_preds.append(torch.sigmoid(model(bx.to(DEVICE))).cpu().numpy().ravel())
        test_preds += np.concatenate(t_preds) / N_FOLDS

    mean_auc = float(np.mean([r["roc_auc"] for r in fold_results]))
    std_auc = float(np.std([r["roc_auc"] for r in fold_results], ddof=1))
    oof_auc = float(roc_auc_score(y_all.astype(np.int32), oof_preds))
    print(f"\n[tabresnet_digit_te] Mean CV={mean_auc:.6f} ± {std_auc:.6f} | OOF={oof_auc:.6f}", flush=True)

    OOF_PATH.parent.mkdir(parents=True, exist_ok=True)
    TEST_PATH_OUT.parent.mkdir(parents=True, exist_ok=True)
    SUB_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVAL_PATH.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        {
            "id": data["id"],
            "fold": folds,
            "y_true": y_all.astype(np.int32),
            "oof_prediction": oof_preds,
        }
    ).to_csv(OOF_PATH, index=False)

    pd.DataFrame({"id": sample["id"], "prediction": test_preds}).to_csv(TEST_PATH_OUT, index=False)

    sub = sample.copy()
    sub["is_fraud"] = test_preds
    sub.to_csv(SUB_PATH, index=False)

    with open(EVAL_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model": "WideDeepPeriodicTabResNet",
                "cv_mean": round(mean_auc, 6),
                "cv_std": round(std_auc, 6),
                "oof_auc": round(oof_auc, 6),
                "folds": fold_results,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
