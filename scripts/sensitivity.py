"""Sensitivity and exploratory analyses that need no new forecasts (protocol section 9):
S3 (shorter storm windows), S4 (H1 relative to model E), S5 (X and P on all their own hours),
S7 (H2 with calib-half quantiles), X1 (May and October 2024 storms), X2 (final vs provisional
Dst) and X3 (superintense category). S1, S2 and S6 are part of E-main.

Uses the hourly rows saved by E-main (checked by SHA-256), the calib forecasts and the Dst
column of all splits. Runs through dstc25/guard.py and is logged in results/test_openings.json.

    python scripts/sensitivity.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dstc25 import bootstrap as bs  # noqa: E402
from dstc25 import crossfit, decisions, guard, intervals, metrics, mondrian, secondary, units  # noqa: E402
from dstc25.features import fill_gaps  # noqa: E402
from dstc25.runinfo import session_info, sha256  # noqa: E402

KEYS = [("X", 1), ("L", 1), ("X", 6), ("L", 6)]
METHODS = ("split", "mond", "dtaci", "aci_0.005", "aci_0.05")
S3_WINDOW = (12, 24)
X1_DAYS = ("2024-05-10", "2024-05-11", "2024-10-10", "2024-10-11")
OUT = ROOT / "results" / "sensitivity"


def ids_of(u: pd.DataFrame, cat: str) -> list[str]:
    return sorted(u.loc[u.category == cat, "unit"])


def draws(u_t: pd.DataFrame, u_c: pd.DataFrame) -> tuple[dict, dict]:
    """Unit lists and bootstrap counts drawn exactly as in E-main (section 13)."""
    ids = {c: ids_of(u_t, c) for c in ("quiet", "moderate", "intense")}
    ids["calib_intense"] = ids_of(u_c, "intense")
    rng = np.random.default_rng(bs.SEED_TEST)
    counts = {c: bs.draw_counts(rng, len(ids[c])) for c in ("quiet", "moderate", "intense")}
    counts["calib_intense"] = bs.draw_counts(np.random.default_rng(bs.SEED_M9), len(ids["calib_intense"]))
    return ids, counts


def test_table(rows: pd.DataFrame, h: int, hours: pd.DataFrame, u: pd.DataFrame, common=None) -> pd.DataFrame:
    a = units.for_forecasts(rows["t_start"], h, hours)
    common = rows["common"].to_numpy() if common is None else common
    values = {k: rows[k] for k in ("se_m", "se_p", "se_e")}
    for m in METHODS:
        if f"cov_{m}" in rows:
            values[f"cov_{m}"] = rows[f"cov_{m}"]
    return metrics.per_unit(a["unit"], common, u.set_index("unit")["n_hours"], values)


def calib_table(calib: pd.DataFrame, m: str, h: int, hours_c, u_c, merged) -> pd.DataFrame:
    ac = units.for_forecasts(calib["t_start"], h, hours_c)
    half, _ = crossfit.halves(calib["t_start"], h, ac["unit"], u_c)
    cov = crossfit.coverage(calib["t_start"], h, calib[f"y_h{h}"].to_numpy(), calib[f"{m}_h{h}"].to_numpy(),
                            calib["dst_t"].to_numpy(), calib[f"common_h{h}"].to_numpy(), half, merged)
    return metrics.per_unit(ac["unit"], calib[f"common_h{h}"].to_numpy(), u_c.set_index("unit")["n_hours"],
                            {"cov_mond": cov["mond"], "cov_dtaci": cov["dtaci"]})


def compact(dec: dict) -> dict:
    return {hyp: {f"{k[0]}_h{k[1]}": {x: v[x] for x in ("estimate", "p", "p_holm", "ci95", "supported")}
                  for k, v in d.items()} for hyp, d in dec.items()}


def main() -> None:
    commit = guard.check(ROOT)
    n_openings = guard.log_opening(ROOT / "results" / "test_openings.json", commit, "sensitivity S3-S7, X1-X3")
    session = session_info()
    OUT.mkdir(parents=True, exist_ok=True)

    e_main = json.loads((ROOT / "results" / "e_main" / "summary.json").read_text())
    rows_path = ROOT / "results" / "forecasts" / "test_rows.parquet"
    if sha256(rows_path) != e_main["test_rows_sha256"]:
        raise SystemExit("test_rows.parquet does not match its SHA-256 in results/e_main/summary.json")
    rows_all = pd.read_parquet(rows_path)
    splits = json.loads((ROOT / "data" / "MANIFEST.json").read_text())["splits"]
    merged = json.loads((ROOT / "results" / "mondrian_classes.json").read_text())
    calib = pd.read_parquet(ROOT / "results" / "forecasts" / "calib.parquet")
    parts = [pd.read_parquet(ROOT / p, columns=["t_start", "Dst"]) for p in
             ("data/processed/train.parquet", "data/processed/calib.parquet", "data/sealed/test.parquet")]
    dst = pd.concat(parts).set_index("t_start")["Dst"]
    filled = fill_gaps(pd.concat(parts[1:], ignore_index=True), columns=("Dst",)).set_index("t_start")["Dst"]

    hours_t, u_t = units.split_units(dst, "test", *splits["test"])
    hours_c, u_c = units.split_units(dst, "calib", *splits["calib"])
    ids, counts = draws(u_t, u_c)
    rows = {(m, h): r.reset_index(drop=True) for (m, h), r in rows_all.groupby(["model", "h"], sort=False)}
    tt = {k: test_table(rows[k], k[1], hours_t, u_t) for k in KEYS}
    ct = {k: calib_table(calib, k[0], k[1], hours_c, u_c, merged[f"h{k[1]}"]["merged_into"]) for k in KEYS}
    report = {"session": session, "commit": commit, "test_openings": n_openings}

    # S3: windows [t_min - 12 h, t_min + 24 h]; all H1-H3 statistics recomputed
    hours_t3, u_t3 = units.split_units(dst, "test", *splits["test"], *S3_WINDOW)
    hours_c3, u_c3 = units.split_units(dst, "calib", *splits["calib"], *S3_WINDOW)
    ids3, counts3 = draws(u_t3, u_c3)
    tt3 = {k: test_table(rows[k], k[1], hours_t3, u_t3) for k in KEYS}
    ct3 = {k: calib_table(calib, k[0], k[1], hours_c3, u_c3, merged[f"h{k[1]}"]["merged_into"]) for k in KEYS}
    report["S3"] = {"window_h": list(S3_WINDOW), "units": {c: len(ids3[c]) for c in ids3},
                    "decisions": compact(decisions.decide(decisions.statistics(tt3, ct3, ids3, counts3)))}

    # S4: H1 with model E as the reference (M6 instead of M1)
    tt_e = {k: t.assign(se_p=t["se_e"]) for k, t in tt.items()}
    report["S4"] = compact({"H1": decisions.decide(decisions.statistics(tt_e, ct, ids, counts))["H1"]})

    # S5: X against P on every hour in which X, P and the target exist (L and E not required)
    s5 = {}
    for h in (1, 6):
        r = rows[("X", h)]
        own = r["se_m"].notna().to_numpy() & r["se_p"].notna().to_numpy()
        t = test_table(r, h, hours_t, u_t, common=own)
        iq, ii = t.loc[ids["quiet"], "included"].to_numpy(), t.loc[ids["intense"], "included"].to_numpy()
        m1q = metrics.skill(t.loc[ids["quiet"], "se_m"][iq], t.loc[ids["quiet"], "se_p"][iq])
        m1i = metrics.skill(t.loc[ids["intense"], "se_m"][ii], t.loc[ids["intense"], "se_p"][ii])
        reps = (1 - bs.weighted_mean(counts["quiet"], t.loc[ids["quiet"], "se_m"], iq)
                / bs.weighted_mean(counts["quiet"], t.loc[ids["quiet"], "se_p"], iq)) \
            - (1 - bs.weighted_mean(counts["intense"], t.loc[ids["intense"], "se_m"], ii)
               / bs.weighted_mean(counts["intense"], t.loc[ids["intense"], "se_p"], ii))
        s5[f"X_h{h}"] = {"hours": int(own.sum()), "hours_e_main": int(r["common"].sum()),
                         "M1_quiet": m1q, "M1_intense": m1i, "H1_delta": m1q - m1i,
                         "p": bs.p_value(reps), "ci95": bs.percentile_ci(reps)}
    report["S5"] = s5

    # S7: H2 with test coverage from C-Mond quantiles of each calib half separately
    s7 = {}
    for m, h in KEYS:
        r = rows[(m, h)]
        ac = units.for_forecasts(calib["t_start"], h, hours_c)
        half, _ = crossfit.halves(calib["t_start"], h, ac["unit"], u_c)
        score_c = np.abs(calib[f"y_h{h}"] - calib[f"{m}_h{h}"]).to_numpy()
        eligible = calib[f"common_h{h}"].to_numpy() & (calib["t_start"] >= mondrian.CALIB_RESIDUALS_FROM).to_numpy()
        cls_c = mondrian.classes(calib["dst_t"].to_numpy())
        cls_t = mondrian.classes(filled.reindex(pd.DatetimeIndex(r["t_start"])).to_numpy())
        score_t = np.abs(r["y"] - r["f"]).to_numpy()
        res_k = {}
        c9 = ct[(m, h)].loc[ids["calib_intense"]]
        for part in (0, 1):
            rr = eligible & (half == part)
            q = intervals.mondrian_q(score_c[rr], cls_c[rr], cls_t, merged[f"h{h}"]["merged_into"])
            cov = np.where(r["common"].to_numpy(), (score_t <= q).astype(float), np.nan)
            t = metrics.per_unit(units.for_forecasts(r["t_start"], h, hours_t)["unit"], r["common"].to_numpy(),
                                 u_t.set_index("unit")["n_hours"], {"cov_half": cov}).loc[ids["intense"]]
            inc = t.included.to_numpy()
            delta = metrics.coverage(c9.cov_mond[c9.included]) - metrics.coverage(t.cov_half[inc])
            reps = bs.weighted_mean(counts["calib_intense"], c9.cov_mond, c9.included.to_numpy()) \
                - bs.weighted_mean(counts["intense"], t.cov_half, inc)
            res_k[["calib_2010_2014", "calib_2015_2019"][part]] = {
                "M2_test": metrics.coverage(t.cov_half[inc]), "delta": delta,
                "p": bs.p_value(reps), "ci95": bs.percentile_ci(reps)}
        res_k["mean_delta"] = float(np.mean([v["delta"] for v in res_k.values()]))
        s7[f"{m}_h{h}"] = res_k
    report["S7"] = s7

    # X1: storms of 10-11 May and 10-11 October 2024 (descriptive)
    days = {pd.Timestamp(d, tz="UTC").date() for d in X1_DAYS}
    chosen = u_t[(u_t.kind == "storm") & u_t.t_min.map(lambda t: t.date() in days)]
    x1 = {}
    for _, w in chosen.iterrows():
        x1[w.unit] = {"t_min": str(w.t_min), "dst_min": float(w.dst_min), "models": {}}
        for m, h in KEYS:
            r = rows[(m, h)]
            a = units.for_forecasts(r["t_start"], h, hours_t)
            sel = r[(a["unit"] == w.unit).to_numpy() & r["common"].to_numpy()]
            idx = pd.DatetimeIndex(sel["t_start"] + pd.Timedelta(hours=h))
            d_min, d_t = secondary.minimum_error(pd.Series(sel.f.to_numpy(), idx), pd.Series(sel.y.to_numpy(), idx))
            x1[w.unit]["models"][f"{m}_h{h}"] = {
                "hours": len(sel), "M2": {k: float(sel[f"cov_{k}"].mean()) for k in METHODS},
                "M4": {k: float(np.median(2 * sel[f"q_{k}"])) for k in METHODS},
                "M8_min_error": d_min, "M8_timing_error": d_t}
    report["X1"] = x1

    # X2: 2020 (final Dst) against 2021-2025 (provisional Dst), by target hour
    x2 = {}
    for (m, h), r in rows.items():
        target = r["t_start"] + pd.Timedelta(hours=h)
        for name, sel in (("2020", target.dt.year == 2020), ("2021_2025", target.dt.year >= 2021)):
            hrs = hours_t[(hours_t.t_target.dt.year == 2020) if name == "2020" else (hours_t.t_target.dt.year >= 2021)]
            n_hours = hrs.groupby("unit").size()
            rs = r[sel.to_numpy()]
            a = units.for_forecasts(rs["t_start"], h, hours_t)
            vals = {k: rs[k] for k in ("se_m", "se_p")}
            for k in METHODS:
                if f"cov_{k}" in rs:
                    vals[f"cov_{k}"] = rs[f"cov_{k}"]
            t = metrics.per_unit(a["unit"], rs["common"].to_numpy(), n_hours, vals)
            res = {}
            for c in ("quiet", "moderate", "intense"):
                cid = [i for i in ids_of(u_t, c) if i in t.index]
                tc = t.loc[cid]
                tc = tc[tc.included]
                if tc.empty:
                    continue
                rc = rs[rs["common"].to_numpy() & a["category"].eq(c).to_numpy()]
                res[c] = {"units": len(tc), "M1": metrics.skill(tc.se_m, tc.se_p),
                          "M3_rmse": float(np.sqrt(rc.se_m.mean())), "M3_mae": float(np.sqrt(rc.se_m).mean())}
                if "cov_mond" in tc:
                    res[c]["M2"] = {k: float(tc[f"cov_{k}"].mean()) for k in METHODS}
            x2.setdefault(f"{m}_h{h}", {})[name] = res
    report["X2"] = x2

    # X3: H1-H3 counterparts for the superintense category (point values only)
    sup = sorted(u_t.loc[u_t.superintense, "unit"])
    x3 = {}
    for k in KEYS:
        t = tt[k]
        ts, tq = t.loc[sup], t.loc[ids["quiet"]]
        ts, tq = ts[ts.included], tq[tq.included]
        c9 = ct[k].loc[ids["calib_intense"]]
        x3[f"{k[0]}_h{k[1]}"] = {
            "windows": len(ts),
            "H1_delta": metrics.skill(tq.se_m, tq.se_p) - metrics.skill(ts.se_m, ts.se_p),
            "H2_delta_vs_calib_intense": metrics.coverage(c9.cov_mond[c9.included]) - metrics.coverage(ts.cov_mond),
            "H3_D": metrics.coverage(ts.cov_dtaci) - metrics.coverage(ts.cov_mond),
            "M2_mond": metrics.coverage(ts.cov_mond), "M2_dtaci": metrics.coverage(ts.cov_dtaci)}
    report["X3"] = x3

    (OUT / "summary.json").write_text(json.dumps(report, indent=1, default=float))
    print(f"test opening no. {n_openings}, commit {commit[:7]}")
    print(f"S3 units: {report['S3']['units']}")
    for hyp in ("H1", "H2", "H3"):
        d = report["S3"]["decisions"][hyp]
        print(f"S3 {hyp}: " + ", ".join(f"{k} {v['estimate']:.3f} ({'supported' if v['supported'] else 'not'})"
                                        for k, v in d.items()))
    print("S4 H1 vs E: " + ", ".join(f"{k} {v['estimate']:.3f} ({'supported' if v['supported'] else 'not'})"
                                      for k, v in report["S4"]["H1"].items()))
    print("S5 X: " + ", ".join(f"{k} delta {v['H1_delta']:.3f} p {v['p']:.4f} ({v['hours']} vs {v['hours_e_main']} h)"
                                for k, v in s5.items()))
    print("S7 H2: " + ", ".join(f"{k} {v['calib_2010_2014']['delta']:.3f} / {v['calib_2015_2019']['delta']:.3f}"
                                f" (mean {v['mean_delta']:.3f})" for k, v in s7.items()))
    print(f"X1 storms: {[(v['t_min'][:16], round(v['dst_min'])) for v in x1.values()]}")
    print("X3 superintense: " + ", ".join(f"{k} D {v['H3_D']:.3f}, M2 C-DtACI {v['M2_dtaci']:.3f}"
                                           for k, v in x3.items()))


if __name__ == "__main__":
    main()
