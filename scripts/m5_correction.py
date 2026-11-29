"""Correction of M5 (interval score) from E-main (protocol section 13, 2026-11-29).

E-main computed M5 with an interval score that was NaN for infinite intervals, and the mean then
skipped those hours, so M5 of the adaptive methods was computed on finite hours only. This
script recomputes M5 from the hourly rows saved by E-main (checked by SHA-256) with the corrected
score: the mean is infinite whenever an interval is infinite. For information it also gives the
mean over finite hours and the number of infinite hours. Decisions on H1-H3 do not use M5.

Runs through dstc25/guard.py and is logged in results/test_openings.json. Writes
results/e_main/m5_corrected.json.

    python scripts/m5_correction.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from dstc25 import guard  # noqa: E402
from dstc25.runinfo import session_info, sha256  # noqa: E402
from e_main import CATEGORIES, METHODS, category_rows, interval_score  # noqa: E402


def main() -> None:
    commit = guard.check(ROOT)
    n_openings = guard.log_opening(ROOT / "results" / "test_openings.json", commit, "M5 correction")
    e_main = json.loads((ROOT / "results" / "e_main" / "summary.json").read_text())
    rows_path = ROOT / "results" / "forecasts" / "test_rows.parquet"
    if sha256(rows_path) != e_main["test_rows_sha256"]:
        raise SystemExit("test_rows.parquet does not match its SHA-256 in results/e_main/summary.json")
    rows_all = pd.read_parquet(rows_path)

    out = {"session": session_info(), "commit": commit, "test_openings": n_openings, "M5": {}}
    for (m, h), rows in rows_all.groupby(["model", "h"], sort=False):
        if "q_mond" not in rows or rows["q_mond"].isna().all():
            continue
        res = {}
        for cat in CATEGORIES:
            rc = rows[category_rows(rows, cat) & rows["common"].to_numpy()]
            res[cat] = {}
            for meth in METHODS:
                s = interval_score(rc.y, rc.f, rc[f"q_{meth}"])
                fin = np.isfinite(s)
                res[cat][meth] = {"M5": float(np.mean(s)) if len(s) else float("nan"),
                                  "M5_finite_hours": float(np.mean(s[fin])) if fin.any() else float("nan"),
                                  "infinite_hours": int((~fin).sum()), "hours": int(len(s)),
                                  "M5_e_main": e_main["metrics"][f"{m}_h{h}"][cat]["M5_interval_score"][meth]}
        out["M5"][f"{m}_h{h}"] = res

    (ROOT / "results" / "e_main" / "m5_corrected.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"test opening no. {n_openings}, commit {commit[:7]}")
    for k, res in out["M5"].items():
        r = res["intense"]
        print(f"{k} intense: " + ", ".join(
            f"{meth} {r[meth]['M5']:.1f} (finite hours {r[meth]['M5_finite_hours']:.1f}, "
            f"{r[meth]['infinite_hours']} infinite; E-main {r[meth]['M5_e_main']:.1f})" for meth in METHODS))


if __name__ == "__main__":
    main()
