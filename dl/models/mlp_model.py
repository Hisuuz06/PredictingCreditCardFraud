from __future__ import annotations

import math

import numpy as np
import torch
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler
from torch import nn

from features.linear_preprocessor import make_linear_preprocessor


class SmoothClipper(BaseEstimator, TransformerMixin):
    """Smoothly bound extreme outliers using x / sqrt(1 + (x / scale)^2)."""

    def __init__(self, scale: float = 3.0) -> None:
        self.scale = scale

    def fit(self, X: np.ndarray, y: object = None) -> SmoothClipper:
        self.is_fitted_ = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        return arr / np.sqrt(1.0 + (arr / self.scale) ** 2)


class PeriodicEmbedding(nn.Module):
    """Learnable periodic embeddings for continuous tabular features (RealMLP-style)."""

    def __init__(self, num_features: int, n_bins: int = 16, sigma: float = 0.1) -> None:
        super().__init__()
        self.num_features = num_features
        self.n_bins = n_bins
        self.freqs = nn.Parameter(torch.randn(num_features, n_bins) * sigma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, num_features) -> (B, num_features * 2 * n_bins)
        angles = 2.0 * math.pi * x.unsqueeze(-1) * self.freqs.unsqueeze(0)
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1).flatten(1)


class RealMLPNet(nn.Module):
    """RealMLP-style tabular network with periodic numeric embeddings and wide skip."""

    def __init__(
        self,
        num_numeric: int,
        total_dim: int,
        *,
        n_bins: int = 16,
        hidden_dims: tuple[int, ...] = (256, 128, 64),
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.num_numeric = num_numeric
        self.periodic = PeriodicEmbedding(num_numeric, n_bins=n_bins, sigma=0.1)
        in_dim = total_dim + num_numeric * 2 * n_bins
        self.input_scale = nn.Parameter(torch.ones(in_dim))
        self.wide_skip = nn.Linear(in_dim, 1)

        layers: list[nn.Module] = []
        cur_dim = in_dim
        for h_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(cur_dim, h_dim),
                    nn.BatchNorm1d(h_dim),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                ]
            )
            cur_dim = h_dim
        layers.append(nn.Linear(cur_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_num = x[:, : self.num_numeric]
        emb = self.periodic(x_num)
        feat = torch.cat([x, emb], dim=1) * self.input_scale
        return self.wide_skip(feat) + self.mlp(feat)


def build_mlp_preprocessor(
    numeric_columns: list[str],
    categorical_columns: list[str],
    boolean_columns: list[str],
    *,
    variant: str = "baseline",
) -> ColumnTransformer:
    """Build fold-safe preprocessing for MLP (`baseline`, `v3_linear`, or `realmlp`)."""
    if variant == "v3_linear":
        return make_linear_preprocessor(use_spline=True)
    if variant == "realmlp":
        return ColumnTransformer(
            transformers=[
                ("numbers", make_pipeline(RobustScaler(), SmoothClipper(3.0)), numeric_columns),
                (
                    "categories",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    categorical_columns,
                ),
                ("booleans", "passthrough", boolean_columns),
            ],
            remainder="drop",
        )
    if variant != "baseline":
        raise ValueError(f"Unsupported MLP variant: {variant}")

    return ColumnTransformer(
        transformers=[
            ("numbers", StandardScaler(), numeric_columns),
            (
                "categories",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_columns,
            ),
            ("booleans", "passthrough", boolean_columns),
        ],
        remainder="drop",
    )


def build_mlp_model(
    input_dim: int,
    *,
    variant: str = "baseline",
    num_numeric: int = 0,
    hidden_dims: tuple[int, ...] = (64, 32),
    dropout: float = 0.2,
) -> nn.Module:
    """Build tabular MLP binary classifier outputting logits."""
    if variant == "realmlp":
        return RealMLPNet(
            num_numeric=num_numeric,
            total_dim=input_dim,
            hidden_dims=hidden_dims,
            dropout=dropout,
        )

    layers: list[nn.Module] = []
    in_dim = input_dim
    for idx, hidden_dim in enumerate(hidden_dims):
        layers.append(nn.Linear(in_dim, hidden_dim))
        layers.append(nn.ReLU())
        if idx == 0 and dropout > 0:
            layers.append(nn.Dropout(dropout))
        in_dim = hidden_dim
    layers.append(nn.Linear(in_dim, 1))
    return nn.Sequential(*layers)
