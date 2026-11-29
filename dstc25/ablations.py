"""Ablations A1-A4 and the repeat X4 (protocol section 9).

Each ablation keeps the configuration and number of trees or epochs selected for the full model
(no re-tuning), seeds 42-46 and the same splits; only the inputs change:
  A1: X without the ring-current group, L without the Dst channel;
  A2: X without the coupling group;  A3: X without the driving-history group;
  A4: X on the ring-current group only.
X4 trains L once more with seed 42 and the full inputs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from dstc25 import features as F

G = F.FEATURE_GROUPS
ABLATIONS = {
    "A1": {"X": [f for f in F.FEATURES if f not in G["ring_current"]],
           "L": [c for c in F.LSTM_CHANNELS if c != "Dst"]},
    "A2": {"X": [f for f in F.FEATURES if f not in G["coupling"]]},
    "A3": {"X": [f for f in F.FEATURES if f not in G["driving_history"]]},
    "A4": {"X": list(G["ring_current"])},
}
SEEDS = (42, 43, 44, 45, 46)
HORIZONS = (1, 6)


def inputs(filled: pd.DataFrame, model: str, columns: list[str]):
    """Inputs restricted to `columns` and a mask of rows where the model can forecast.

    X: feature table (missing values allowed); L: windows of the chosen channels, valid where
    those channels are complete over the whole 24 h window."""
    if model == "X":
        x = F.build_features(filled)[columns]
        return x, np.ones(len(x), dtype=bool)
    windows, _ = F.lstm_windows(filled)
    keep = [F.LSTM_CHANNELS.index(c) for c in columns]
    x = np.ascontiguousarray(windows[:, :, keep])
    return x, ~np.isnan(x).any(axis=(1, 2))


def file_name(name: str, model: str, h: int, seed: int) -> str:
    return f"{name}_{model}_h{h}_seed{seed}{'.json' if model == 'X' else '.pt'}"


def runs() -> list[tuple[str, str, int, int, list[str]]]:
    """(name, model, horizon, seed, columns) of every model to train, ablations first, then X4."""
    out = [(name, m, h, s, cols) for name, spec in ABLATIONS.items() for m, cols in spec.items()
           for h in HORIZONS for s in SEEDS]
    out += [("X4", "L", h, 42, list(F.LSTM_CHANNELS)) for h in HORIZONS]
    return out


def ensemble(x, ok: np.ndarray, rows: np.ndarray, model: str, paths: list) -> tuple[np.ndarray, list]:
    """Mean forecast over seeds for `rows` (indices into x), NaN where the model cannot forecast;
    also the single-seed forecasts. `paths` are model files already checked against SHA-256."""
    if model == "X":
        from dstc25 import xgb_model as M
        xr = x.iloc[rows]
    else:
        from dstc25 import lstm_model as M
        xr = x[rows]
    valid = ok[rows]
    singles = []
    for p in paths:
        m = M.load(p)
        pred = np.full(len(rows), np.nan)
        pred[valid] = m.predict(xr[valid] if model == "L" else xr.loc[valid])
        singles.append(pred)
    return np.mean(singles, axis=0), singles
