"""Inputs of ablations A1-A4 and the list of models to train (protocol section 9)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dstc25 import ablations  # noqa: E402
from dstc25 import features as F  # noqa: E402


def test_feature_sets():
    a = ablations.ABLATIONS
    assert not any(f.startswith(("Dst", "dDst")) for f in a["A1"]["X"]) and len(a["A1"]["X"]) == 44 - 7
    assert "Dst" not in a["A1"]["L"] and len(a["A1"]["L"]) == 7
    assert len(a["A2"]["X"]) == 41 and "Newell" not in a["A2"]["X"] and "VBs_mean3h" in a["A2"]["X"]
    assert len(a["A3"]["X"]) == 34 and not any("_mean" in f or "_sum" in f for f in a["A3"]["X"])
    assert set(a["A4"]["X"]) == set(F.FEATURE_GROUPS["ring_current"])


def test_runs():
    r = ablations.runs()
    assert len(r) == 20 + 3 * 10 + 2  # A1: X and L; A2-A4: X only; then X4 for both horizons
    assert len([x for x in r if x[0] == "A1"]) == 20 and len([x for x in r if x[0] == "A2"]) == 10
    assert r[-2:] == [("X4", "L", 1, 42, F.LSTM_CHANNELS), ("X4", "L", 6, 42, F.LSTM_CHANNELS)]
    names = [ablations.file_name(n, m, h, s) for n, m, h, s, _ in r]
    assert len(set(names)) == len(names)


def test_lstm_without_dst_is_valid_where_dst_is_missing():
    n = 60
    t = pd.date_range("2005-01-01", periods=n, freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"t_start": t, **{c: rng.normal(400 if c == "V" else 5, 1, n) for c in F.SOLAR_WIND},
                       "Dst": rng.normal(-20, 5, n)})
    df.loc[40, "Dst"] = np.nan
    df.loc[41:45, "Dst"] = np.nan  # a gap longer than the 3 h fill limit
    filled = F.fill_gaps(df)
    _, full_ok = ablations.inputs(filled, "L", F.LSTM_CHANNELS)
    x, ok = ablations.inputs(filled, "L", ablations.ABLATIONS["A1"]["L"])
    assert x.shape == (n, 24, 7)
    assert ok[23:].all() and not full_ok[44:50].all()
    feats, ok_x = ablations.inputs(filled, "X", ablations.ABLATIONS["A4"]["X"])
    assert list(feats.columns) == ablations.ABLATIONS["A4"]["X"] and ok_x.all()
