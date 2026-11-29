"""Figures of the report from the saved results. Reads only files in results/ (the hourly test
rows are checked against their SHA-256 in results/e_main/summary.json); no data split is opened.
Writes PNG files to results/figures/.

    python scripts/make_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dstc25.runinfo import sha256  # noqa: E402

RES = ROOT / "results"
OUT = RES / "figures"

# categorical slots 1-3 of the reference palette (validated for all pairs), text and grid inks
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
METHOD_STYLE = {"split": ("C-split", BLUE, "o", "-"), "mond": ("C-Mond", ORANGE, "s", "--"),
                "dtaci": ("C-DtACI", AQUA, "^", "-.")}
MODEL_STYLE = {"E": ("E (AK2)", BLUE, "o", "-"), "X": ("X (XGBoost)", ORANGE, "s", "--"),
               "L": ("L (LSTM)", AQUA, "^", "-.")}
GANNON = "test-S065"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2, "lines.markersize": 5, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def label(key: str) -> str:
    m, h = key.split("_h")
    return {"X": "XGBoost", "L": "LSTM", "E": "AK2"}[m] + f", h = {h} h"


def fig_coverage_curves(abl: dict) -> None:
    keys = ["X_h1", "L_h1", "X_h6", "L_h6"]
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 6.0), sharex=True, sharey=True)
    for ax, k in zip(axes.ravel(), keys):
        curve = abl["M13"][k]
        levels = [float(x) for x in curve]
        ax.plot([0.45, 1.0], [0.45, 1.0], color=INK2, linewidth=1, linestyle=":", zorder=1)
        for meth, (name, color, marker, ls) in METHOD_STYLE.items():
            y = [curve[str(lv) if str(lv) in curve else f"{lv}"]["intense"][meth] for lv in levels]
            ax.plot(levels, y, color=color, marker=marker, linestyle=ls, label=name, zorder=3)
        ax.set_title(label(k), color=INK, fontsize=9)
        ax.set_xlim(0.45, 1.0)
        ax.set_ylim(0.2, 1.0)
    for ax in axes[1]:
        ax.set_xlabel("nominal coverage")
    for ax in axes[:, 0]:
        ax.set_ylabel("empirical coverage, intense storms")
    axes[0, 0].legend(loc="upper left")
    fig.suptitle("Coverage curves in intense storms of cycle 25 (M13); dotted line: nominal", color=INK, fontsize=10)
    fig.savefig(OUT / "fig1_coverage_curves.png")
    plt.close(fig)


def fig_dose_response(sec: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.6), sharex="col")
    for col, h in enumerate((1, 6)):
        ax = axes[0, col]
        for m, (name, color, marker, ls) in MODEL_STYLE.items():
            bins = sec["results"][f"{m}_h{h}"]["M11"][::-1]  # shallow to deep
            x = np.arange(len(bins))
            ax.plot(x, [b["M1"] for b in bins], color=color, marker=marker, linestyle=ls, label=name)
        ax.axhline(0, color=INK2, linewidth=1)
        ax.set_title(f"skill M1 vs persistence, h = {h} h", color=INK, fontsize=9)
        ax.set_ylabel("M1" if col == 0 else "")
        ax = axes[1, col]
        bins = sec["results"][f"L_h{h}"]["M11"][::-1]
        x = np.arange(len(bins))
        for meth, (name, color, marker, ls) in METHOD_STYLE.items():
            ax.plot(x, [b[f"M2_{meth}"] for b in bins], color=color, marker=marker, linestyle=ls, label=name)
        ax.axhline(0.9, color=INK2, linewidth=1, linestyle=":")
        ax.set_ylim(0, 1.0)
        ax.set_title(f"coverage M2 (LSTM), h = {h} h", color=INK, fontsize=9)
        ax.set_ylabel("M2" if col == 0 else "")
        ax.set_xticks(x)
        ax.set_xticklabels([f"({int(b['bin'][0])}, {int(b['bin'][1])}], n = {b['windows']}" for b in bins],
                           fontsize=7, rotation=35, ha="right", rotation_mode="anchor")
        ax.set_xlabel("storm minimum Dst [nT]")
    fig.suptitle("Skill and coverage by storm depth (M11); n = number of storm windows", color=INK, fontsize=10)
    fig.tight_layout(rect=(0, 0, 0.8, 1))
    for row in (0, 1):
        axes[row, 1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.savefig(OUT / "fig3_dose_response.png")
    plt.close(fig)


def fig_gannon(rows: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 6.0), sharex=True)
    for ax, h in zip(axes, (1, 6)):
        r = rows[(rows.model == "L") & (rows.h == h) & (rows.unit == GANNON) & rows.common].copy()
        t = pd.to_datetime(r.t_start) + pd.Timedelta(hours=h)
        q = r.q_mond.to_numpy()
        ax.fill_between(t, r.f - q, r.f + q, color=ORANGE, alpha=0.22, linewidth=0, label="C-Mond 90% interval")
        q = r.q_dtaci.to_numpy()
        finite = np.isfinite(q)
        for sign in (-1, 1):
            ax.plot(t, np.where(finite, r.f + sign * q, np.nan), color=AQUA, linewidth=1.2,
                    label="C-DtACI 90% interval" if sign == 1 else None)
        inf = ~np.isfinite(r.q_dtaci.to_numpy())
        ymin = min(r.y.min(), r.f.min()) - 40
        ax.scatter(t[inf], np.full(inf.sum(), ymin + 10), marker="|", s=40, color=AQUA,
                   label="C-DtACI interval infinite")
        ax.plot(t, r.y, color=INK, linewidth=1.5, label="observed Dst")
        ax.plot(t, r.f, color=BLUE, linewidth=2, linestyle="--", label="LSTM forecast")
        ax.set_ylim(ymin, max(r.y.max(), r.f.max()) + 40)
        ax.set_ylabel("Dst [nT]")
        ax.set_title(f"h = {h} h", color=INK, fontsize=9)
    axes[0].legend(loc="lower right", fontsize=7)
    axes[1].set_xlabel("target time (UTC)")
    fig.autofmt_xdate()
    fig.suptitle("Storm of 10-12 May 2024 (minimum -406 nT): LSTM forecasts and intervals", color=INK, fontsize=10)
    fig.savefig(OUT / "fig2_may2024_storm.png")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    e_main = json.loads((RES / "e_main" / "summary.json").read_text())
    rows_path = RES / "forecasts" / "test_rows.parquet"
    if sha256(rows_path) != e_main["test_rows_sha256"]:
        raise SystemExit("test_rows.parquet does not match its SHA-256 in results/e_main/summary.json")
    fig_coverage_curves(json.loads((RES / "ablations" / "summary.json").read_text()))
    fig_dose_response(json.loads((RES / "secondary" / "summary.json").read_text()))
    fig_gannon(pd.read_parquet(rows_path))
    print(f"Wrote {len(list(OUT.glob('*.png')))} figures to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
