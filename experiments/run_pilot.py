"""
FAST pilot driver (parallel, checkpointed, resumable).

Config: 1 repeat x 10 splits (canonical getCVSplits outer folds), SMALL grid,
inner_folds=3, all 50 datasets x 5 models = 250 cells.

Parallelism: joblib loky, N_WORKERS processes, each model single-threaded
(n_jobs=1) to avoid oversubscription. Target: full pilot under ~15 min.

Checkpointed + resumable: each finished (dataset, model) cell is written to its
own sidecar results/_pilot_cells/<dataset>__<model>.parquet (atomic temp+rename).
A re-run SKIPS any cell whose sidecar exists. The merged results/pilot.parquet is
rebuilt from sidecars at the end (and on `summarize`).

PILOT-ONLY SPEED COMPROMISE (noted in the report):
  Datasets with p > PRESCREEN_TRIGGER_P get a univariate SelectKBest(f_classif,
  k=PRESCREEN_K) pre-screen INSIDE the leakage-free Pipeline, only to keep the
  pilot inside its time budget. Low-dimensional datasets run EXACT. The full
  study runs prescreen as a deliberate ablation, not a blanket speed hack.
"""
from __future__ import annotations

import os
import sys
import time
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
CELLS = os.path.join(RESULTS, "_pilot_cells")
MERGED = os.path.join(RESULTS, "pilot.parquet")

NUM_SPLITS = 10
NUM_REPEATS = 1
GRID_SIZE = "small"
INNER_FOLDS = 3
PRESCREEN_TRIGGER_P = 500
PRESCREEN_K = 200
N_WORKERS = 9


def _cell_path(nm, model):
    safe = nm.replace("/", "_")
    return os.path.join(CELLS, f"{safe}__{model}.parquet")


def _run_cell(nm, model):
    cp = _cell_path(nm, model)
    if os.path.exists(cp):
        return nm, model, None, None  # already done
    t0 = time.time()
    X, y = radMLBench.loadData(nm, return_X_y=True, local_cache_dir=CACHE)
    X = np.asarray(X, float)
    y = np.asarray(y).ravel().astype(int)
    p = X.shape[1]
    prescreen = PRESCREEN_K if p > PRESCREEN_TRIGGER_P else None
    folds = radMLBench.getCVSplits((X, y), num_splits=NUM_SPLITS,
                                   num_repeats=NUM_REPEATS)
    knobs = Knobs(grid_size=GRID_SIZE, inner_folds=INNER_FOLDS,
                  prescreen_k=prescreen)
    try:
        r = estimate_bias(X, y, folds, model, knobs)
        err = None
    except Exception as e:  # noqa: BLE001
        r = dict(model=model, n=X.shape[0], p=p, pn_ratio=p / X.shape[0],
                 flat_auc=np.nan, nested_auc=np.nan, bias=np.nan)
        err = str(e)[:200]
    wall = time.time() - t0
    row = dict(dataset=nm, **r, cell_wall_s=wall,
               prescreen_applied=prescreen, error=err)
    tmp = cp + ".tmp"
    pd.DataFrame([row]).to_parquet(tmp, index=False)
    os.replace(tmp, cp)
    return nm, model, r.get("bias", float("nan")), wall


def _migrate_old_checkpoint():
    """If an earlier serial run left results/pilot.parquet, seed the sidecars."""
    if os.path.exists(MERGED) and not os.listdir(CELLS):
        old = pd.read_parquet(MERGED)
        for _, r in old.iterrows():
            cp = _cell_path(r["dataset"], r["model"])
            if not os.path.exists(cp):
                pd.DataFrame([r.to_dict()]).to_parquet(cp, index=False)
        print(f"Migrated {len(old)} cells from prior pilot.parquet into sidecars")


def main():
    os.makedirs(CELLS, exist_ok=True)
    _migrate_old_checkpoint()
    names = radMLBench.listDatasets()
    jobs = [(nm, m) for nm in names for m in MODELS
            if not os.path.exists(_cell_path(nm, m))]
    total = len(names) * len(MODELS)
    print(f"Pilot: {total} cells, {total - len(jobs)} done, {len(jobs)} to run, "
          f"{N_WORKERS} workers", flush=True)
    t0 = time.time()
    out = Parallel(n_jobs=N_WORKERS, backend="loky", verbose=10)(
        delayed(_run_cell)(nm, m) for (nm, m) in jobs
    )
    print(f"\nPilot finished: ran {len(out)} cells in {(time.time()-t0)/60:.1f} min")
    merge()
    summarize()


def merge():
    parts = [pd.read_parquet(os.path.join(CELLS, f))
             for f in os.listdir(CELLS) if f.endswith(".parquet")]
    if parts:
        df = pd.concat(parts, ignore_index=True)
        df = df.sort_values(["dataset", "model"]).reset_index(drop=True)
        df.to_parquet(MERGED, index=False)
        return df
    return pd.DataFrame()


def summarize():
    df = merge()
    if len(df) == 0:
        print("no cells")
        return
    b = df["bias"].dropna().values
    print("\n================ PILOT BIAS DISTRIBUTION ================")
    print(f"  cells with bias: {len(b)} / {len(df)}")
    if len(b):
        qs = np.quantile(b, [0.05, 0.25, 0.5, 0.75, 0.95])
        print(f"  mean   = {b.mean():+.4f}")
        print(f"  median = {np.median(b):+.4f}")
        print(f"  q05/q25/q50/q75/q95 = "
              f"{qs[0]:+.4f}/{qs[1]:+.4f}/{qs[2]:+.4f}/{qs[3]:+.4f}/{qs[4]:+.4f}")
        print(f"  min/max = {b.min():+.4f} / {b.max():+.4f}")
        for thr in (0.01, 0.03, 0.05):
            print(f"  #cells bias > {thr:.2f} : {(b > thr).sum():3d} "
                  f"({100*(b > thr).mean():.0f}%)")
        print(f"  #cells bias < 0   : {(b < 0).sum():3d} "
              f"({100*(b < 0).mean():.0f}%)")
    print("\n  mean bias by model:")
    for m, g in df.groupby("model"):
        bb = g["bias"].dropna()
        print(f"    {m:7s} mean={bb.mean():+.4f} median={bb.median():+.4f} "
              f"n={len(bb)}")
    print("\n  mean bias by p/n regime:")
    df = df.copy()
    df["regime"] = pd.cut(df["pn_ratio"], [0, 1, 5, 20, 1e9],
                          labels=["p<=n", "mild", "strong", "extreme"])
    for reg, g in df.groupby("regime", observed=True):
        bb = g["bias"].dropna()
        print(f"    {str(reg):8s} mean={bb.mean():+.4f} median={bb.median():+.4f} "
              f"n={len(bb)}")
    print("\n================ PER-CELL WALL-CLOCK ================")
    w = df["cell_wall_s"].dropna()
    print(f"  total cell-seconds = {w.sum():.0f}s ({w.sum()/60:.1f} min)")
    print(f"  mean/median per cell = {w.mean():.1f}s / {w.median():.1f}s")
    print("\n  HEAVIEST 10 CELLS:")
    for _, r in df.sort_values("cell_wall_s", ascending=False).head(10).iterrows():
        print(f"    {r['dataset']:28s} {r['model']:7s} p={int(r['p']):5d} "
              f"wall={r['cell_wall_s']:6.1f}s bias={r['bias']:+.4f} "
              f"prescreen={r['prescreen_applied']}")
    print("=" * 56)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summarize":
        summarize()
    else:
        main()
