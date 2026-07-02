"""
FULL study driver (build only; DO NOT run yet).

Estimands on canonical getCVSplits folds:  10 splits x 10 repeats = 100 outer
folds.  FULL grids.  Inner CV tuning for NESTED.  All 50 datasets x 5 models,
swept over the ablation grid (grid_size, prescreen_k, inner_folds, calibration).

Parallelism:
  joblib dataset-level parallelism with N_WORKERS (~9) processes; each worker
  runs models SINGLE-THREADED (n_jobs=1 everywhere) to avoid CPU oversubscription
  on a 12-core box (9 workers x 1 thread leaves headroom for the OS + I/O).

Crash-safety / resumability (resumable, mirroring the companion driver):
  - The unit of work is one (dataset, model, ablation-config) CELL.
  - Each finished cell is APPENDED to results/results.parquet via a per-cell
    sidecar file (results/_cells/<hash>.parquet) that is atomically written,
    then merged. A re-run rebuilds the merged parquet from sidecars and SKIPS
    any cell whose sidecar already exists -> append-as-you-go, no lost work on
    crash, no double-counting.
  - Per-cell wall-clock is logged in every row (flat_time_s, nested_time_s,
    cell_wall_s, cost_multiplier).

Launch (later, overnight):
    python3 experiments/run_study.py            # full sweep
    python3 experiments/run_study.py --main-only# only the primary config
    python3 experiments/run_study.py --merge    # just rebuild merged parquet
"""
from __future__ import annotations

import os
import sys
import time
import json
import hashlib
import argparse
import itertools
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import radMLBench  # noqa: E402
from cv_estimator import estimate_bias, Knobs, MODELS  # noqa: E402

CACHE = os.path.join(ROOT, "data_cache")
RESULTS = os.path.join(ROOT, "results")
CELLS = os.path.join(RESULTS, "_cells")
MERGED = os.path.join(RESULTS, "results.parquet")

# ---- FULL design ----
NUM_SPLITS = 10
NUM_REPEATS = 10
N_WORKERS = 9  # dataset/cell-level processes; each model is single-threaded

# ---- Ablation grid (the ablation specification (a-d)) ----
# PRIMARY config (the headline RQ1/RQ2/RQ3 numbers):
PRIMARY = dict(grid_size="large", prescreen_k=None, inner_folds=5,
               calibration=True)
# Ablation sweep around the primary (one knob varied at a time + key crosses):
ABLATIONS = [
    PRIMARY,
    dict(grid_size="small", prescreen_k=None, inner_folds=5, calibration=False),
    dict(grid_size="large", prescreen_k=None, inner_folds=3, calibration=False),
    dict(grid_size="large", prescreen_k=50,   inner_folds=5, calibration=False),
    dict(grid_size="large", prescreen_k=200,  inner_folds=5, calibration=False),
    dict(grid_size="large", prescreen_k=500,  inner_folds=5, calibration=False),
]


def _cfg_id(nm, model, knob_dict) -> str:
    key = json.dumps(dict(dataset=nm, model=model, **knob_dict,
                          splits=NUM_SPLITS, repeats=NUM_REPEATS), sort_keys=True)
    return hashlib.md5(key.encode()).hexdigest()[:16]


def _cell_path(cid: str) -> str:
    return os.path.join(CELLS, f"{cid}.parquet")


def _build_jobs(main_only: bool):
    names = radMLBench.listDatasets()
    knob_sets = [PRIMARY] if main_only else ABLATIONS
    jobs = []
    for nm in names:
        for knob in knob_sets:
            for m in MODELS:
                cid = _cfg_id(nm, m, knob)
                if os.path.exists(_cell_path(cid)):
                    continue  # resumable: skip completed cell
                jobs.append((nm, m, knob, cid))
    return jobs


def _run_cell(nm, model, knob_dict, cid):
    """Run one (dataset, model, config) cell and atomically write its sidecar."""
    t0 = time.time()
    X, y = radMLBench.loadData(nm, return_X_y=True, local_cache_dir=CACHE)
    X = np.asarray(X, float)
    y = np.asarray(y).ravel().astype(int)
    p = X.shape[1]
    folds = radMLBench.getCVSplits((X, y), num_splits=NUM_SPLITS,
                                   num_repeats=NUM_REPEATS)
    knobs = Knobs(**knob_dict)
    try:
        r = estimate_bias(X, y, folds, model, knobs)
        err = None
    except Exception as e:  # noqa: BLE001
        r = dict(model=model, n=X.shape[0], p=p, pn_ratio=p / X.shape[0],
                 flat_auc=np.nan, nested_auc=np.nan, bias=np.nan)
        err = str(e)[:300]
    row = {"dataset": nm, "config_id": cid, **knob_dict, **r,
           "cell_wall_s": time.time() - t0, "error": err}
    # atomic write: temp then rename
    tmp = _cell_path(cid) + ".tmp"
    pd.DataFrame([row]).to_parquet(tmp, index=False)
    os.replace(tmp, _cell_path(cid))
    return cid, row.get("bias", float("nan")), row["cell_wall_s"]


def merge():
    if not os.path.isdir(CELLS):
        print("no cells yet")
        return
    parts = [pd.read_parquet(os.path.join(CELLS, f))
             for f in os.listdir(CELLS) if f.endswith(".parquet")]
    if not parts:
        print("no cells yet")
        return
    df = pd.concat(parts, ignore_index=True)
    df.to_parquet(MERGED, index=False)
    print(f"Merged {len(df)} cells -> {MERGED}")
    return df


def main(main_only: bool):
    os.makedirs(CELLS, exist_ok=True)
    jobs = _build_jobs(main_only)
    n_total_cells = (len(radMLBench.listDatasets()) * len(MODELS)
                     * (1 if main_only else len(ABLATIONS)))
    done = n_total_cells - len(jobs)
    print(f"FULL study: {n_total_cells} cells total, {done} done, "
          f"{len(jobs)} to run, {N_WORKERS} workers")
    t0 = time.time()
    # batch dispatch; results stream back as each cell finishes (append-as-you-go
    # is handled inside _run_cell via the sidecar, so a crash loses nothing).
    results = Parallel(n_jobs=N_WORKERS, backend="loky", verbose=5)(
        delayed(_run_cell)(nm, m, knob, cid) for (nm, m, knob, cid) in jobs
    )
    elapsed = time.time() - t0
    print(f"Ran {len(results)} cells in {elapsed/3600:.2f} h")
    merge()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--main-only", action="store_true",
                    help="run only the PRIMARY config (no ablations)")
    ap.add_argument("--merge", action="store_true",
                    help="just rebuild merged parquet from sidecars")
    args = ap.parse_args()
    if args.merge:
        merge()
    else:
        main(args.main_only)
