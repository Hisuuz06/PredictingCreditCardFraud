"""Leakage-free Digit Decomposition v2 + Rich Interactions + Frequency + Inner-Fold Logit TE."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.model_selection import StratifiedKFold

from features import feature_config as cfg

CONTINUOUS_SPECS: tuple[tuple[str, int], ...] = (
    ("amount_usd", 100),
    ("hours_since_last_txn", 100),
    ("distance_from_home_km", 100),
    ("account_balance_usd", 100),
    ("velocity_score", 10),
    ("merchant_risk_score", 10),
)

DISCRETE_INT_COLS: tuple[str, ...] = (
    "customer_age",
    "card_age_months",
    "txn_count_last_24h",
    "cvv_retry_count",
    "time_of_day_hour",
    "day_of_week",
    "prior_disputes",
)

PAIR_TE_DEFS: tuple[tuple[str, str], ...] = (
    ("merchant_category", "auth_method"),
    ("merchant_category", "channel"),
    ("channel", "device_type"),
    ("ip_country_mismatch", "is_foreign_transaction"),
    ("billing_shipping_mismatch", "used_vpn"),
    ("cvv_retry_count", "prior_disputes"),
    ("cvv_retry_count", "auth_method"),
    ("txn_count_last_24h", "cvv_retry_count"),
    ("time_of_day_hour", "day_of_week"),
    ("customer_age", "merchant_category"),
    ("customer_age", "card_age_months"),
    ("merchant_category", "card_type"),
    ("auth_method", "channel"),
    ("is_new_merchant", "used_vpn"),
    ("is_ai_generated_scam_attempt", "auth_method"),
)


def extract_digit_keys(df: pd.DataFrame) -> pd.DataFrame:
    """Create deterministic discrete/digit and interaction keys from raw columns."""
    keys = pd.DataFrame(index=df.index)

    for c in cfg.CAT_COLS:
        keys[c] = df[c].astype(str)
    for c in cfg.BOOL_COLS:
        keys[c] = df[c].astype(np.int8).astype(str)
    for c in DISCRETE_INT_COLS:
        keys[c] = df[c].astype(np.int32).astype(str)

    # Full 6-boolean risk pattern (26+ distinct patterns, fraud rate 0.007..0.797)
    keys["bool_6_combo"] = (
        df[cfg.BOOL_COLS].astype(np.int8).astype(str).agg("".join, axis=1)
    )
    # Top high-signal 3-way combo: cvv_retry + auth_method + ip_mismatch
    keys["cvv__auth__ip"] = (
        df["cvv_retry_count"].astype(np.int8).astype(str)
        + "_"
        + df["auth_method"].astype(str)
        + "_"
        + df["ip_country_mismatch"].astype(np.int8).astype(str)
    )

    for c1, c2 in PAIR_TE_DEFS:
        keys[f"{c1}__{c2}"] = df[c1].astype(str) + "_" + df[c2].astype(str)

    for col, mult in CONTINUOUS_SPECS:
        vals = np.maximum(df[col].to_numpy(dtype=np.float64), 0.0)
        scaled = np.round(vals * mult).astype(np.int64)
        int_part = scaled // mult
        frac_part = scaled % mult

        keys[f"{col}_frac"] = pd.Series(frac_part, index=df.index).astype(str)
        d_m1 = (scaled // (mult // 10)) % 10
        d0 = int_part % 10
        d1 = (int_part // 10) % 10
        d2 = (int_part // 100) % 10

        keys[f"{col}_d_m1"] = pd.Series(d_m1, index=df.index).astype(str)
        if mult == 100:
            keys[f"{col}_d_m2"] = pd.Series(scaled % 10, index=df.index).astype(str)

        keys[f"{col}_d0"] = pd.Series(d0, index=df.index).astype(str)
        keys[f"{col}_d1"] = pd.Series(d1, index=df.index).astype(str)
        keys[f"{col}_d2"] = pd.Series(d2, index=df.index).astype(str)
        keys[f"{col}_d1_d0"] = pd.Series(d1 * 10 + d0, index=df.index).astype(str)
        keys[f"{col}_d0_dm1"] = pd.Series(d0 * 10 + d_m1, index=df.index).astype(str)

        if col in ("hours_since_last_txn", "distance_from_home_km", "velocity_score", "merchant_risk_score"):
            keys[f"{col}_int"] = pd.Series(int_part, index=df.index).astype(str)
        elif col == "amount_usd":
            keys[f"{col}_bin10"] = pd.Series(np.minimum(int_part // 10, 200), index=df.index).astype(str)
            keys[f"{col}_exact"] = pd.Series(scaled, index=df.index).astype(str)
        elif col == "account_balance_usd":
            keys[f"{col}_bin100"] = pd.Series(np.minimum(int_part // 100, 300), index=df.index).astype(str)

        s_vals = np.where(vals > 0, vals, 1.0)
        exps = np.floor(np.log10(s_vals))
        lead = np.floor(s_vals / (10.0 ** exps)).astype(np.int32)
        keys[f"{col}_lead"] = pd.Series(np.where(vals > 0, lead, 0), index=df.index).astype(str)

    # Cross-column digit pairs on strongest continuous variables
    keys["amt_frac__hrs_frac"] = keys["amount_usd_frac"] + "_" + keys["hours_since_last_txn_frac"]
    keys["vel_int__risk_int"] = keys["velocity_score_int"] + "_" + keys["merchant_risk_score_int"]
    return keys


class DigitTEEncoder:
    """Fold-safe encoder producing frequency and smoothed log-odds TE features."""

    def __init__(self, smoothing: float = 20.0, n_inner_splits: int = 5, seed: int = 42) -> None:
        self.smoothing = smoothing
        self.n_inner_splits = n_inner_splits
        self.seed = seed
        self.global_logit_: float = 0.0
        self.global_mean_: float = 0.0
        self.freq_maps_: dict[str, dict[str, float]] = {}
        self.te_logit_maps_: dict[str, dict[str, float]] = {}
        self.te_oof_: np.ndarray | None = None
        self.key_cols_: list[str] = []
        self.q_bins_64_: dict[str, np.ndarray] = {}
        self.q_bins_128_: dict[str, np.ndarray] = {}

    def _compute_te_logit_map(self, series: pd.Series, y: np.ndarray, g_mean: float) -> dict[str, float]:
        codes, uniques = pd.factorize(series, sort=False)
        valid = codes >= 0
        v_codes = codes[valid]
        v_y = y[valid].astype(np.float64)
        counts = np.bincount(v_codes, minlength=len(uniques)).astype(np.float64)
        sums = np.bincount(v_codes, weights=v_y, minlength=len(uniques))
        smoothed = (sums + self.smoothing * g_mean) / (counts + self.smoothing)
        clipped = np.clip(smoothed, 1e-6, 1.0 - 1e-6)
        g_logit = float(logit(np.clip(g_mean, 1e-6, 1.0 - 1e-6)))
        woe = (logit(clipped) - g_logit).astype(np.float32)
        return dict(zip(uniques.tolist(), woe.tolist()))

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> DigitTEEncoder:
        n = float(len(df))
        self.global_mean_ = float(np.mean(y))
        self.global_logit_ = float(logit(np.clip(self.global_mean_, 1e-6, 1.0 - 1e-6)))

        self.q_bins_64_ = {}
        self.q_bins_128_ = {}
        for col, _ in CONTINUOUS_SPECS:
            arr = df[col].to_numpy(dtype=np.float64)
            self.q_bins_64_[col] = np.unique(np.quantile(arr, np.linspace(0.0, 1.0, 65)))
            self.q_bins_128_[col] = np.unique(np.quantile(arr, np.linspace(0.0, 1.0, 129)))

        keys = self._build_all_keys(df)
        self.key_cols_ = list(keys.columns)

        self.freq_maps_ = {}
        self.te_logit_maps_ = {}
        for col in self.key_cols_:
            vc = keys[col].value_counts() / n
            self.freq_maps_[col] = vc.astype(np.float32).to_dict()
            self.te_logit_maps_[col] = self._compute_te_logit_map(keys[col], y, self.global_mean_)

        skf = StratifiedKFold(n_splits=self.n_inner_splits, shuffle=True, random_state=self.seed)
        te_oof = np.zeros((len(df), len(self.key_cols_)), dtype=np.float32)
        for tr_idx, va_idx in skf.split(keys, y):
            y_tr = y[tr_idx]
            g_tr = float(np.mean(y_tr))
            for j, col in enumerate(self.key_cols_):
                enc = self._compute_te_logit_map(keys[col].iloc[tr_idx], y_tr, g_tr)
                te_oof[va_idx, j] = keys[col].iloc[va_idx].map(enc).fillna(0.0).to_numpy(dtype=np.float32)
        self.te_oof_ = te_oof
        return self

    def _build_all_keys(self, df: pd.DataFrame) -> pd.DataFrame:
        keys = extract_digit_keys(df)
        for col, edges in self.q_bins_64_.items():
            if len(edges) > 2:
                q_idx = np.searchsorted(edges[1:-1], df[col].to_numpy(dtype=np.float64), side="right")
                keys[f"{col}_q64"] = pd.Series(q_idx, index=df.index).astype(str)
        for col, edges in self.q_bins_128_.items():
            if len(edges) > 2:
                q_idx = np.searchsorted(edges[1:-1], df[col].to_numpy(dtype=np.float64), side="right")
                keys[f"{col}_q128"] = pd.Series(q_idx, index=df.index).astype(str)
        return keys

    def transform(self, df: pd.DataFrame, *, is_train: bool = False) -> pd.DataFrame:
        keys = self._build_all_keys(df)
        out: dict[str, np.ndarray] = {}

        if is_train and self.te_oof_ is not None and len(df) == len(self.te_oof_):
            for j, col in enumerate(self.key_cols_):
                out[f"te_logit_{col}"] = self.te_oof_[:, j]
        else:
            for col in self.key_cols_:
                enc = self.te_logit_maps_[col]
                out[f"te_logit_{col}"] = keys[col].map(enc).fillna(0.0).to_numpy(dtype=np.float32)

        for col in self.key_cols_:
            fmap = self.freq_maps_[col]
            out[f"freq_{col}"] = np.log1p(
                keys[col].map(fmap).fillna(0.0).to_numpy(dtype=np.float32) * 1000.0
            ).astype(np.float32)

        return pd.DataFrame(out, index=df.index)
