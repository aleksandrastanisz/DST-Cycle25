"""Evaluation of ablations A1-A4, the repeat X4 and the coverage curves M13 (protocol sections 8-9).

Ablations are evaluated on the E-main common set, with C-split, C-Mond and C-DtACI built exactly
as in E-main; M1, M2 and M7 are reported with differences from the full model and 95 % bootstrap
intervals from the E-main draws (seed 2026). X4 compares the original and the repeated LSTM with
seed 42. M13 gives coverage at nominal levels 50-95 % for the full models.

Every model file is checked against its SHA-256 before use. Runs through dstc25/guard.py and is
logged in results/test_openings.json.

    python scripts/ablations_eval.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dstc25 import ablations, forecast, guard, main_intervals, metrics, secondary, units  # noqa: E402
from dstc25 import bootstrap as bs  # noqa: E402
from dstc25 import features as F  # noqa: E402
from dstc25.runinfo import session_info, sha256  # noqa: E402

HORIZONS = (1, 6)
METHODS = ("split", "mond", "dtaci")
CATEGORIES = ("quiet", "moderate", "intense")
LEVELS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
OUT = ROOT / "results" / "ablations"


def checked(record: dict, fname: str) -> Path:
    entry = record["models"][fname]
    path = ROOT / entry["path"]
    if sha256(path) != entry["sha256"]:
        raise SystemExit(f"{fname} does not match its SHA-256 in results/ablation_models.json")
    return path


def evaluate(f: pd.DataFrame, fc: np.ndarray, h: int, is_eval, calib_end, merged, hours_t, u_t, alpha=0.1,
             methods=METHODS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-unit table and hourly rows of one forecast on the test period (E-main common set)."""
    common = f[f"common_h{h}"].to_numpy()
    if np.isnan(fc[common]).any():
        raise SystemExit("a forecast is missing on the E-main common set")
    run = main_intervals.run(f["t_start"], f[f"y_h{h}"].to_numpy(), fc, f["dst_t"].to_numpy(), common,
                             is_eval, h, calib_end, merged, alpha=alpha, methods=methods)
    ft = f[is_eval].reset_index(drop=True)
    y = ft[f"y_h{h}"].to_numpy()
    rows = pd.DataFrame({"t_start": ft["t_start"], "common": common[is_eval], "y": y, "f": fc[is_eval],
                         "se_m": (fc[is_eval] - y) ** 2, "se_p": (ft[f"P_h{h}"].to_numpy() - y) ** 2})
    a = units.for_forecasts(rows["t_start"], h, hours_t)
    rows["unit"], rows["category"], rows["phase"] = a["unit"], a["category"], a["phase"]
    values = {"se_m": rows.se_m, "se_p": rows.se_p}
    for m in methods:
        rows[f"q_{m}"] = run[m]["q"][is_eval]
        rows[f"cov_{m}"] = run[m]["covered"][is_eval]
        values[f"cov_{m}"] = rows[f"cov_{m}"]
    table = metrics.per_unit(rows["unit"], rows["common"].to_numpy(), u_t.set_index("unit")["n_hours"], values)
    return table, rows


def m7_indicator(rows: pd.DataFrame, u_t: pd.DataFrame, h: int, ids: list[str]) -> np.ndarray:
    """1 if the window's M7 shift is >= h, 0 if smaller, NaN if undefined; in the order of ids."""
    w = secondary.per_window(rows, u_t, h).set_index("unit")
    k = w["M7_shift"].reindex(ids)
    return np.where(k.isna(), np.nan, (k >= h).astype(float))


def compare(t_a, t_b, rows_a, rows_b, ids, counts, u_t, h) -> dict:
    """Metrics of a (ablation) and differences a - b (full model) with 95 % bootstrap intervals."""
    out = {}
    for c in CATEGORIES:
        ta, tb = t_a.loc[ids[c]], t_b.loc[ids[c]]
        inc = ta.included.to_numpy() & tb.included.to_numpy()
        cnt = counts[c]

        def m1(t):
            return 1 - bs.weighted_mean(cnt, t.se_m, inc) / bs.weighted_mean(cnt, t.se_p, inc)

        res = {"M1": metrics.skill(ta.se_m[inc], ta.se_p[inc]),
               "dM1": metrics.skill(ta.se_m[inc], ta.se_p[inc]) - metrics.skill(tb.se_m[inc], tb.se_p[inc]),
               "dM1_ci95": bs.percentile_ci(m1(ta) - m1(tb))}
        for m in METHODS:
            d = ta[f"cov_{m}"].to_numpy() - tb[f"cov_{m}"].to_numpy()
            res[f"M2_{m}"] = metrics.coverage(ta[f"cov_{m}"][inc])
            res[f"dM2_{m}"] = float(np.mean(d[inc]))
            res[f"dM2_{m}_ci95"] = bs.percentile_ci(bs.weighted_mean(cnt, d, inc))
        if c != "quiet":
            ka, kb = m7_indicator(rows_a, u_t, h, ids[c]), m7_indicator(rows_b, u_t, h, ids[c])
            ok = inc & np.isfinite(ka) & np.isfinite(kb)
            res["M7_share_shift_ge_h"] = float(np.mean(ka[ok]))
            res["dM7_share"] = float(np.mean(ka[ok] - kb[ok]))
            res["dM7_share_ci95"] = bs.percentile_ci(bs.weighted_mean(cnt, ka - kb, ok))
        out[c] = res
    return out


def main() -> None:
    commit = guard.check(ROOT)
    n_openings = guard.log_opening(ROOT / "results" / "test_openings.json", commit, "ablations A1-A4, X4, M13")
    session = session_info()
    OUT.mkdir(parents=True, exist_ok=True)

    splits = json.loads((ROOT / "data" / "MANIFEST.json").read_text())["splits"]
    merged = json.loads((ROOT / "results" / "mondrian_classes.json").read_text())
    e_main = json.loads((ROOT / "results" / "e_main" / "summary.json").read_text())
    train = pd.read_parquet(ROOT / "data" / "processed" / "train.parquet")
    calib = pd.read_parquet(ROOT / "data" / "processed" / "calib.parquet")
    test = pd.read_parquet(ROOT / "data" / "sealed" / "test.parquet")
    record_main = forecast.load_record(ROOT / "results" / "final_models.json")
    record_abl = json.loads((ROOT / "results" / "ablation_models.json").read_text())

    f = forecast.forecast_split(train, pd.concat([calib, test], ignore_index=True), ROOT / "models", record_main)
    rows_saved = pd.read_parquet(ROOT / "results" / "forecasts" / "test_rows.parquet")
    if sha256(ROOT / "results" / "forecasts" / "test_rows.parquet") != e_main["test_rows_sha256"]:
        raise SystemExit("test_rows.parquet does not match its SHA-256 in results/e_main/summary.json")
    calib_end = pd.Timestamp(splits["calib"][1], tz="UTC")
    test_lo = pd.Timestamp(splits["test"][0], tz="UTC")

    dst = pd.concat([d[["t_start", "Dst"]] for d in (train, calib, test)]).set_index("t_start")["Dst"]
    hours_t, u_t = units.split_units(dst, "test", *splits["test"])
    ids = {c: sorted(u_t.loc[u_t.category == c, "unit"]) for c in CATEGORIES}
    rng = np.random.default_rng(bs.SEED_TEST)  # the E-main draws: quiet, moderate, intense
    counts = {c: bs.draw_counts(rng, len(ids[c])) for c in CATEGORIES}

    joined = pd.concat([train, calib, test], ignore_index=True)
    filled = F.fill_gaps(joined)
    rows_idx = np.arange(len(train), len(joined))
    cache = {}
    report = {"session": session, "commit": commit, "test_openings": n_openings,
              "ablations": {}, "X4": {}, "M13": {}}

    for h in HORIZONS:
        is_eval = np.asarray(f["t_start"] + pd.Timedelta(hours=h) >= test_lo)
        mm = merged[f"h{h}"]["merged_into"]
        full = {}
        for m in ("X", "L"):
            fc = f[f"{m}_h{h}"].to_numpy()
            saved = rows_saved[(rows_saved.model == m) & (rows_saved.h == h)]
            if not np.allclose(fc[is_eval], saved["f"].to_numpy(), atol=1e-3, equal_nan=True):
                raise SystemExit(f"forecasts of {m} h={h} differ from the E-main rows")
            full[m] = evaluate(f, fc, h, is_eval, calib_end, mm, hours_t, u_t)

        for name, spec in ablations.ABLATIONS.items():
            for m, cols in spec.items():
                key = (m, tuple(cols))
                if key not in cache:
                    cache[key] = ablations.inputs(filled, m, cols)
                x, ok = cache[key]
                paths = [checked(record_abl, ablations.file_name(name, m, h, s)) for s in ablations.SEEDS]
                fc, _ = ablations.ensemble(x, ok, rows_idx, m, paths)
                t, rows = evaluate(f, fc, h, is_eval, calib_end, mm, hours_t, u_t)
                report["ablations"][f"{name}_{m}_h{h}"] = compare(t, full[m][0], rows, full[m][1], ids, counts, u_t, h)

        # X4: original and repeated LSTM with seed 42 (single models, no ensemble)
        key = ("L", tuple(F.LSTM_CHANNELS))
        if key not in cache:
            cache[key] = ablations.inputs(filled, "L", F.LSTM_CHANNELS)
        x, ok = cache[key]
        rep, _ = ablations.ensemble(x, ok, rows_idx, "L", [checked(record_abl, ablations.file_name("X4", "L", h, 42))])
        orig = f[f"L_h{h}_seed42"].to_numpy()
        common = f[f"common_h{h}"].to_numpy() & is_eval
        y = f[f"y_h{h}"].to_numpy()
        diff = np.abs(rep[common] - orig[common])
        res = {"mean_abs_diff_nT": float(diff.mean()), "max_abs_diff_nT": float(diff.max()),
               "rmse_original": float(np.sqrt(np.mean((orig[common] - y[common]) ** 2))),
               "rmse_repeat": float(np.sqrt(np.mean((rep[common] - y[common]) ** 2)))}
        t_o, _ = evaluate(f, orig, h, is_eval, calib_end, mm, hours_t, u_t, methods=())
        t_r, _ = evaluate(f, rep, h, is_eval, calib_end, mm, hours_t, u_t, methods=())
        for c in CATEGORIES:
            to, tr = t_o.loc[ids[c]], t_r.loc[ids[c]]
            inc = to.included.to_numpy()
            res[f"M1_{c}_original"] = metrics.skill(to.se_m[inc], to.se_p[inc])
            res[f"M1_{c}_repeat"] = metrics.skill(tr.se_m[inc], tr.se_p[inc])
        report["X4"][f"L_h{h}"] = res

        # M13: coverage at nominal levels for the full models
        for m in ("X", "L"):
            curve = {}
            for level in LEVELS:
                t, _ = evaluate(f, f[f"{m}_h{h}"].to_numpy(), h, is_eval, calib_end, mm, hours_t, u_t,
                                alpha=round(1 - level, 10))
                curve[str(level)] = {c: {meth: metrics.coverage(t.loc[ids[c]][f"cov_{meth}"][t.loc[ids[c]].included])
                                         for meth in METHODS} for c in CATEGORIES}
            report["M13"][f"{m}_h{h}"] = curve

    (OUT / "summary.json").write_text(json.dumps(report, indent=1, default=float))
    print(f"test opening no. {n_openings}, commit {commit[:7]}")
    for k, v in report["ablations"].items():
        q, i = v["quiet"], v["intense"]
        print(f"{k}: M1 quiet {q['M1']:.3f} (d {q['dM1']:+.3f}), intense {i['M1']:.3f} (d {i['dM1']:+.3f} "
              f"[{i['dM1_ci95'][0]:+.3f}, {i['dM1_ci95'][1]:+.3f}]), M2 intense C-Mond {i['M2_mond']:.3f} "
              f"(d {i['dM2_mond']:+.3f}), M7 shift>=h {i['M7_share_shift_ge_h']:.2f} (d {i['dM7_share']:+.2f})")
    for k, v in report["X4"].items():
        print(f"X4 {k}: mean |diff| {v['mean_abs_diff_nT']:.2f} nT, max {v['max_abs_diff_nT']:.1f} nT, "
              f"RMSE {v['rmse_original']:.2f} vs {v['rmse_repeat']:.2f}, M1 intense "
              f"{v['M1_intense_original']:.3f} vs {v['M1_intense_repeat']:.3f}")
    for k, v in report["M13"].items():
        print(f"M13 {k} intense: " + ", ".join(
            f"{lvl} " + "/".join(f"{v[lvl]['intense'][m]:.2f}" for m in METHODS) for lvl in v))


if __name__ == "__main__":
    main()
