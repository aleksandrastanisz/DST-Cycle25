"""Train the models of ablations A1-A4 and of the repeat X4 on train (protocol section 9).

Configurations and numbers of trees or epochs are those selected for the full models in tuning.
Models go to models/ablations/ and models/x4/; results/ablation_models.json records the session,
the inputs and the SHA-256 of every file. Existing models are not trained again (resume).
Uses train only.

    python scripts/train_ablations.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dstc25 import ablations  # noqa: E402
from dstc25 import features as F  # noqa: E402
from dstc25.runinfo import session_info, sha256  # noqa: E402

RECORD = ROOT / "results" / "ablation_models.json"


def main() -> None:
    session = session_info()
    if session["uncommitted_changes"]:
        print("Warning: tracked files have uncommitted changes; this is recorded in the results.")
    record = json.loads(RECORD.read_text()) if RECORD.exists() else {"sessions": [], "models": {}}
    record["sessions"].append(session)
    df = pd.read_parquet(ROOT / "data" / "processed" / "train.parquet")
    filled = F.fill_gaps(df)
    targets = {h: F.targets(df, (h,))[f"y_h{h}"].to_numpy(dtype=float) for h in ablations.HORIZONS}
    cache = {}

    for name, model, h, seed, cols in ablations.runs():
        folder = ROOT / "models" / ("x4" if name == "X4" else "ablations")
        folder.mkdir(parents=True, exist_ok=True)
        fname = ablations.file_name(name, model, h, seed)
        path = folder / fname
        if path.exists() and fname in record["models"]:
            continue
        summary = json.loads((ROOT / "results" / "tuning" / f"{model}_h{h}.json").read_text())["summary"]
        config, n_iter = summary["selected_config"], summary["final_iter"]
        key = (model, tuple(cols))
        if key not in cache:
            cache[key] = ablations.inputs(filled, model, cols)
        x, ok = cache[key]
        usable = ok & ~pd.isna(targets[h])
        t0 = time.perf_counter()
        if model == "X":
            from dstc25 import xgb_model as M
            m = M.fit(x.loc[usable], targets[h][usable], config, seed, n_trees=n_iter)
        else:
            from dstc25 import lstm_model as M
            m = M.fit(x[usable], targets[h][usable], config, seed, n_epochs=n_iter)
        m.save(path)
        record["models"][fname] = {
            "ablation": name, "model": model, "horizon": h, "seed": seed, "inputs": cols,
            "config": config, "iterations": n_iter, "train_rows": int(usable.sum()),
            "session": len(record["sessions"]) - 1, "sha256": sha256(path),
            "path": str(path.relative_to(ROOT)).replace("\\", "/"),
        }
        RECORD.write_text(json.dumps(record, indent=1))
        print(f"{fname}: {len(cols)} inputs, {n_iter} {'trees' if model == 'X' else 'epochs'}, "
              f"{int(usable.sum())} rows, {(time.perf_counter() - t0) / 60:.1f} min")
    RECORD.write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
