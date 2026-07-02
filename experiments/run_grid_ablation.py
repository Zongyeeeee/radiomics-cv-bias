#!/usr/bin/env python3
"""Targeted grid-size ablation launcher .

Runs ONLY the small-grid arm of the ablation sweep, for the four fast model
families (logreg, linsvm, rbfsvm, rf), across all 50 datasets, on the SAME
canonical folds and leakage-free pipeline as the primary run. XGBoost is
excluded here: its extreme-dimensional cells are the compute bottleneck and it
is the lowest-bias family, so it is not needed to demonstrate the grid-size
mechanism (bias grows with the amount of selection). Cells are checkpointed and
resumable exactly like the main run (one sidecar per cell in results/_cells/).

Usage:
    caffeinate -is python3 experiments/run_grid_ablation.py
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import radMLBench  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from run_study import _run_cell, _cfg_id, _cell_path, N_WORKERS  # noqa: E402

# small-grid arm of the ABLATIONS sweep (one knob varied vs PRIMARY)
GRID_ABLATION = dict(grid_size="small", prescreen_k=None, inner_folds=5,
                     calibration=False)
ABLATION_MODELS = ["logreg", "linsvm", "rbfsvm", "rf"]  # skip xgb (bottleneck)


def main():
    names = radMLBench.listDatasets()
    jobs = []
    for nm in names:
        for m in ABLATION_MODELS:
            cid = _cfg_id(nm, m, GRID_ABLATION)
            if os.path.exists(_cell_path(cid)):
                continue  # resumable
            jobs.append((nm, m, GRID_ABLATION, cid))
    total = len(names) * len(ABLATION_MODELS)
    print(f"GRID-SIZE ablation (small grid): {total} cells, "
          f"{total - len(jobs)} done, {len(jobs)} to run, {N_WORKERS} workers")
    t0 = time.time()
    Parallel(n_jobs=N_WORKERS, backend="loky", verbose=5)(
        delayed(_run_cell)(nm, m, knob, cid) for (nm, m, knob, cid) in jobs
    )
    print(f"Done in {(time.time() - t0) / 3600:.2f} h")


if __name__ == "__main__":
    main()
