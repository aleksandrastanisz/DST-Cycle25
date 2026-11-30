"""Lowest split threshold on each Dst feature in the saved X models (protocol section 13, 2026-11-30).

Diagnostic of a defect found after E-main: with tree_method = hist and the default max_bin, no
saved X model splits any Dst lag below about -128 nT, so for a lower Dst(t) the forecast of X does
not depend on its level. Reads the model files only (no data, no test split). Writes
results/diagnostics/x_split_thresholds.json.

    python scripts/x_split_thresholds.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dstc25.runinfo import session_info, sha256  # noqa: E402

DST_FEATURES = ("Dst_lag", "dDst")


def lowest_splits(path: Path) -> dict[str, float]:
    """Lowest split threshold per Dst feature, read from the JSON model file."""
    learner = json.loads(path.read_text(encoding="utf-8"))["learner"]
    names = learner["feature_names"]
    lowest: dict[str, float] = {}
    for tree in learner["gradient_booster"]["model"]["trees"]:
        for idx, cond, left in zip(tree["split_indices"], tree["split_conditions"],
                                   tree["left_children"]):
            name = names[idx]
            if left != -1 and name.startswith(DST_FEATURES):
                lowest[name] = min(lowest.get(name, float("inf")), float(cond))
    return dict(sorted(lowest.items()))


def main() -> None:
    paths = sorted((ROOT / "models").glob("X_h*_seed*.json"))
    paths += sorted((ROOT / "models" / "ablations").glob("A*_X_h*_seed*.json"))
    models = {p.relative_to(ROOT).as_posix(): {"sha256": sha256(p), "lowest": lowest_splits(p)}
              for p in paths}
    lags = [v for m in models.values() for k, v in m["lowest"].items() if k.startswith("Dst_lag")]
    out = {"session": session_info(), "lowest_dst_lag_split": min(lags), "models": models}
    target = ROOT / "results" / "diagnostics" / "x_split_thresholds.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"lowest Dst lag split over {len(models)} models: {min(lags)} nT")


if __name__ == "__main__":
    main()
