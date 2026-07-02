"""
Dataset metadata / regime table builder.

Loops getMetaData (and a quick loadData to confirm TRUE shape) over all 50
radMLBench datasets and writes:
  - results/dataset_regime.parquet  (machine-readable; RQ3 regressor matrix)
  - results/dataset_regime.csv       (human-readable Table 1)

Columns: dataset, n, p, pn_ratio (=p/n), class_balance, modality, pathology,
authors, outcome, doi/source, plus regime-derived features used by RQ3
(log_n, log_pn, class_imbalance = |balance/100 - 0.5|).

Prints the regime coverage (min/median/max of n, p, p/n, class_balance).

CPU-only, deterministic, no leakage (read-only metadata).
"""
from __future__ import annotations

import os
import time
import numpy as np
import pandas as pd
import radMLBench


def _load_with_retry(nm, cache, tries=5, base_sleep=2.0):
    """radMLBench downloads from GitHub raw; transient 5xx/timeouts happen.
    Retry with backoff. Cached datasets return instantly on the first try."""
    last = None
    for i in range(tries):
        try:
            return radMLBench.loadData(nm, return_X_y=True, local_cache_dir=cache)
        except Exception as e:  # noqa: BLE001 (network errors vary)
            last = e
            time.sleep(base_sleep * (i + 1))
    raise RuntimeError(f"failed to load {nm} after {tries} tries: {last}")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
CACHE = os.path.join(ROOT, "data_cache")


def build_table() -> pd.DataFrame:
    names = radMLBench.listDatasets()
    rows = []
    for nm in names:
        md = radMLBench.getMetaData(nm)
        # Confirm the TRUE shape from the loaded array, not just the metadata.
        X, y = _load_with_retry(nm, CACHE)
        n, p = X.shape
        y = np.asarray(y).ravel()
        # Empirical positive-class fraction (independent of metadata rounding).
        pos_frac = float(np.mean(y == y.max())) if y.size else float("nan")
        class_balance_meta = md.get("ClassBalance")  # percent of majority? see note below
        rows.append(
            dict(
                dataset=nm,
                n=int(n),
                p=int(p),
                pn_ratio=float(p) / float(n),
                np_ratio=float(n) / float(p),
                # metadata ClassBalance is the majority-class percentage (0-100)
                class_balance=(
                    float(class_balance_meta)
                    if class_balance_meta is not None
                    else float("nan")
                ),
                pos_frac_empirical=round(pos_frac, 4),
                modality=md.get("modality"),
                pathology=md.get("pathology"),
                authors=md.get("authors"),
                outcome=md.get("outcome"),
                year=md.get("year"),
                software=md.get("software"),
                doi=md.get("publication_doi"),
                download_source=md.get("download_source"),
                meta_dimensionality=md.get("Dimensionality"),
                meta_nFeatures=md.get("nFeatures"),
                meta_nInstances=md.get("nInstances"),
                broken_features=md.get("BrokenFeatures"),
                missings=md.get("Missings"),
            )
        )
    df = pd.DataFrame(rows)

    # ---- RQ3 regime-derived regressors (standardized later in the model) ----
    df["log_n"] = np.log(df["n"])
    df["log_p"] = np.log(df["p"])
    df["log_pn"] = np.log(df["pn_ratio"])
    # |balance - 0.5| measured on the 0-1 majority fraction
    df["class_imbalance"] = (df["class_balance"] / 100.0 - 0.5).abs()

    df = df.sort_values("dataset").reset_index(drop=True)
    return df


def print_regime_coverage(df: pd.DataFrame) -> None:
    def trip(col):
        s = df[col]
        return f"min={s.min():.3g}  median={s.median():.3g}  max={s.max():.3g}"

    print("\n================ REGIME COVERAGE (n=%d datasets) ================" % len(df))
    print(f"  n (instances)   : {trip('n')}")
    print(f"  p (features)    : {trip('p')}")
    print(f"  p/n ratio       : {trip('pn_ratio')}")
    print(f"  class_balance %% : {trip('class_balance')}")
    print(f"  modalities      : {sorted(df['modality'].dropna().unique().tolist())}")
    print(f"  #pathologies    : {df['pathology'].nunique()}")
    # Regime buckets used as a sanity check for RQ3 coverage.
    print("\n  p/n regime buckets:")
    for lo, hi, lab in [(0, 1, "p<=n  (p/n<=1)"),
                        (1, 5, "mild   (1<p/n<=5)"),
                        (5, 20, "strong (5<p/n<=20)"),
                        (20, 1e9, "extreme(p/n>20)")]:
        c = ((df["pn_ratio"] > lo) & (df["pn_ratio"] <= hi)).sum()
        print(f"    {lab:22s}: {c:2d} datasets")
    print("=" * 64)


def main():
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(CACHE, exist_ok=True)
    df = build_table()
    pq = os.path.join(RESULTS, "dataset_regime.parquet")
    csv = os.path.join(RESULTS, "dataset_regime.csv")
    df.to_parquet(pq, index=False)
    df.to_csv(csv, index=False)
    print(f"Wrote {pq}")
    print(f"Wrote {csv}")
    print_regime_coverage(df)


if __name__ == "__main__":
    main()
