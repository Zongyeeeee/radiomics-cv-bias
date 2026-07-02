"""
aggregate.py — this study descriptive layer.

Loads ALL per-cell sidecars (results/_cells/*.parquet, READ-ONLY), merges them
into results/results.parquet, joins regime metadata, and computes the
descriptive RQ1/RQ2/RQ4 numbers: overall bias distribution, by-model bias,
by-regime bias (p/n bins), and per-dataset Full-model (PRIMARY config) gaps.

Robust to PARTIAL / growing data: it analyzes whatever cells have completed and
re-runs cleanly when the full 250 land. Does NOT call run_study.py; it only
reads the sidecars and re-creates the merged parquet itself.

Writes results/results-summary.md (descriptive section) and the merged
results/results.parquet. Prints the headline numbers.

Run:  python3 experiments/aggregate.py
"""
from __future__ import annotations

import os
import glob
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
CELLS = os.path.join(RESULTS, "_cells")
MERGED = os.path.join(RESULTS, "results.parquet")
REGIME_CSV = os.path.join(RESULTS, "dataset_regime.csv")
SUMMARY = os.path.join(RESULTS, "results-summary.md")

MODELS = ["logreg", "linsvm", "rbfsvm", "rf", "xgb"]
# PRIMARY config that defines the headline "Full-model" estimand (run_study.py).
PRIMARY = dict(grid_size="large", prescreen_k=None, inner_folds=5,
               calibration=True)
# p/n regime bins (left-open intervals): p<=n / mild / strong / extreme.
REGIME_EDGES = [0.0, 1.0, 3.0, 10.0, np.inf]
REGIME_LABELS = ["p<=n", "mild", "strong", "extreme"]


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_cells() -> pd.DataFrame:
    """Read every sidecar parquet (skipping unreadable/errored ones)."""
    paths = sorted(glob.glob(os.path.join(CELLS, "*.parquet")))
    parts = []
    for pth in paths:
        try:
            parts.append(pd.read_parquet(pth))
        except Exception as e:  # noqa: BLE001 — a half-written sidecar; skip it
            print(f"[skip unreadable cell] {os.path.basename(pth)}: {e}")
    if not parts:
        raise SystemExit(f"No readable cells found in {CELLS}")
    df = pd.concat(parts, ignore_index=True)
    # Drop cells the estimator flagged as errored or that lack a finite bias.
    if "error" in df.columns:
        df = df[df["error"].isna()]
    df = df[np.isfinite(df["bias"])].reset_index(drop=True)
    return df


def load_regime() -> pd.DataFrame:
    return pd.read_csv(REGIME_CSV)


def regime_bin(pn: pd.Series) -> pd.Series:
    return pd.cut(pn, bins=REGIME_EDGES, labels=REGIME_LABELS, right=True)


def primary_mask(df: pd.DataFrame) -> pd.Series:
    """Select the PRIMARY (Full-model) config rows. prescreen_k None matches NaN."""
    m = pd.Series(True, index=df.index)
    for k, v in PRIMARY.items():
        if k not in df.columns:
            continue
        col = df[k]
        if v is None:
            m &= col.isna()
        else:
            m &= (col == v)
    return m


def build_merged() -> pd.DataFrame:
    """Merge cells with regime metadata; write results.parquet; return joined df."""
    cells = load_cells()
    cells.to_parquet(MERGED, index=False)  # re-create merged parquet from sidecars
    reg = load_regime()
    keep = ["dataset", "modality", "class_balance", "class_imbalance",
            "log_n", "log_p", "log_pn", "year", "pathology"]
    keep = [c for c in keep if c in reg.columns]
    df = cells.merge(reg[keep], on="dataset", how="left", suffixes=("", "_reg"))
    df["regime"] = regime_bin(df["pn_ratio"])
    return df


# --------------------------------------------------------------------------- #
# Descriptive blocks
# --------------------------------------------------------------------------- #
def fmt(x, nd=4):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def bias_distribution(b: np.ndarray) -> dict:
    b = np.asarray(b, float)
    return dict(
        n=len(b),
        mean=float(np.mean(b)),
        median=float(np.median(b)),
        std=float(np.std(b, ddof=1)) if len(b) > 1 else float("nan"),
        q05=float(np.quantile(b, 0.05)),
        q25=float(np.quantile(b, 0.25)),
        q75=float(np.quantile(b, 0.75)),
        q95=float(np.quantile(b, 0.95)),
        n_gt_001=int(np.sum(b > 0.01)),
        n_gt_003=int(np.sum(b > 0.03)),
        n_gt_005=int(np.sum(b > 0.05)),
        pct_flat_gt_nested=100.0 * float(np.mean(b > 0)),
    )


def main():
    df = build_merged()
    prim = df[primary_mask(df)].copy()
    # Fall back to all rows if PRIMARY filter is empty (defensive for odd partials).
    use = prim if len(prim) else df
    tag = "PRIMARY (Full-model) config" if len(prim) else "ALL configs (no PRIMARY rows yet)"

    lines = []

    def out(s=""):
        lines.append(s)
        print(s)

    n_cells = len(use)
    n_ds = use["dataset"].nunique()
    n_models_present = use["model"].nunique()
    out(f"# Results Summary  (auto-generated)")
    out()
    out(f"_Descriptive layer over {tag}: {n_cells} cells, "
        f"{n_ds}/50 datasets, {n_models_present}/5 models._")
    out(f"_(Full PRIMARY design = 50 datasets x 5 models = 250 cells; "
        f"this run analyzes {n_cells}.)_")
    out()

    # ---- RQ2: overall bias distribution ----
    d = bias_distribution(use["bias"].values)
    out("## RQ1/RQ2 — Overall optimistic bias (flat AUC − nested AUC)")
    out()
    out(f"- cells: **{d['n']}**")
    out(f"- mean bias: **{fmt(d['mean'])}**  |  median: **{fmt(d['median'])}**  "
        f"|  std: {fmt(d['std'])}")
    out(f"- quantiles: 5%={fmt(d['q05'])}, 25%={fmt(d['q25'])}, "
        f"75%={fmt(d['q75'])}, 95%={fmt(d['q95'])}")
    out(f"- cells with bias > 0.01: **{d['n_gt_001']}** "
        f"({100*d['n_gt_001']/d['n']:.1f}%)")
    out(f"- cells with bias > 0.03: **{d['n_gt_003']}** "
        f"({100*d['n_gt_003']/d['n']:.1f}%)")
    out(f"- cells with bias > 0.05: **{d['n_gt_005']}** "
        f"({100*d['n_gt_005']/d['n']:.1f}%)")
    out(f"- % cells where flat > nested (optimistic): "
        f"**{d['pct_flat_gt_nested']:.1f}%**")
    out()

    # ---- RQ4: by-model bias ----
    out("## RQ4 — Bias by model")
    out()
    out("| model | n cells | mean bias | median | std | %flat>nested | "
        "mean cost mult |")
    out("|---|---|---|---|---|---|---|")
    for m in MODELS:
        sub = use[use["model"] == m]
        if not len(sub):
            out(f"| {m} | 0 | — | — | — | — | — |")
            continue
        b = sub["bias"].values
        cm = sub["cost_multiplier"].mean() if "cost_multiplier" in sub else float("nan")
        out(f"| {m} | {len(sub)} | {fmt(np.mean(b))} | {fmt(np.median(b))} | "
            f"{fmt(np.std(b, ddof=1)) if len(b)>1 else '—'} | "
            f"{100*np.mean(b>0):.1f}% | {fmt(cm, 2)} |")
    out()

    # ---- RQ3 (descriptive): by-regime bias ----
    out("## RQ3 (descriptive) — Bias by p/n regime")
    out()
    out("Regime bins on p/n: p<=n (≤1), mild (1–3], strong (3–10], extreme (>10).")
    out()
    out("| regime | n cells | n datasets | mean bias | median | %flat>nested |")
    out("|---|---|---|---|---|---|")
    for r in REGIME_LABELS:
        sub = use[use["regime"] == r]
        if not len(sub):
            out(f"| {r} | 0 | 0 | — | — | — |")
            continue
        b = sub["bias"].values
        out(f"| {r} | {len(sub)} | {sub['dataset'].nunique()} | "
            f"{fmt(np.mean(b))} | {fmt(np.median(b))} | {100*np.mean(b>0):.1f}% |")
    out()

    # ---- Per-dataset Full-model gaps (mean bias across the 5 models) ----
    out("## Per-dataset Full-model gap (mean bias across models, PRIMARY config)")
    out()
    g = (use.groupby("dataset")
            .agg(n_models=("model", "nunique"),
                 mean_bias=("bias", "mean"),
                 max_bias=("bias", "max"),
                 pn_ratio=("pn_ratio", "first"),
                 n=("n", "first"),
                 p=("p", "first"),
                 regime=("regime", "first"))
            .reset_index()
            .sort_values("mean_bias", ascending=False))
    out(f"_{len(g)} datasets; showing top-15 and bottom-5 by mean bias._")
    out()
    out("| dataset | n | p | p/n | regime | #models | mean bias | max bias |")
    out("|---|---|---|---|---|---|---|---|")
    show = pd.concat([g.head(15), g.tail(5)]).drop_duplicates(subset="dataset")
    for _, row in show.iterrows():
        out(f"| {row['dataset']} | {int(row['n'])} | {int(row['p'])} | "
            f"{row['pn_ratio']:.2f} | {row['regime']} | {int(row['n_models'])} | "
            f"{fmt(row['mean_bias'])} | {fmt(row['max_bias'])} |")
    out()
    out("_Full per-dataset table is in tables.md (Table 1 join) and "
        "results.parquet._")
    out()

    # Write descriptive section to the summary file (stats.py appends after it).
    marker = "<!-- STATS-SECTION -->"
    body = "\n".join(lines) + f"\n\n{marker}\n"
    with open(SUMMARY, "w") as f:
        f.write(body)

    print()
    print(f"[merged parquet] {MERGED}  ({len(df)} cells)")
    print(f"[summary written] {SUMMARY}")
    print(f"[HEADLINE] mean bias={d['mean']:.4f}  median={d['median']:.4f}  "
          f"%flat>nested={d['pct_flat_gt_nested']:.1f}%  cells={d['n']}")


if __name__ == "__main__":
    main()
