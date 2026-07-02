"""
make_tables.py — this study paper-ready tables -> results/tables.md.

  Table 1 — dataset_regime summary (counts by modality & p/n regime; ranges).
  Table 2 — per-model bias + Wilcoxon p (Holm) + verdict.
  Table 3 — RQ3 mixed-effects regression (standardized coefficients).

READ-ONLY on sidecars (via aggregate/stats helpers). Robust to partial data;
deterministic. Run after aggregate.py:
    python3 experiments/make_tables.py
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from aggregate import (ROOT, RESULTS, MODELS, REGIME_LABELS, REGIME_EDGES,
                       load_regime, regime_bin, build_merged, primary_mask)
from stats import holm, fit_rq3_quiet

TABLES = os.path.join(RESULTS, "tables.md")


def load_primary():
    df = build_merged()
    prim = df[primary_mask(df)].copy()
    return prim if len(prim) else df


def table1(reg, prim, L):
    reg = reg.copy()
    reg["regime"] = regime_bin(reg["pn_ratio"])
    done = set(prim["dataset"].unique())
    L.append("## Table 1 — Dataset regime summary (radMLBench, 50 datasets)\n")
    L.append("| group | datasets | n (min–med–max) | p (min–med–max) | "
             "p/n (min–med–max) | class-balance % (min–max) | #done |")
    L.append("|---|---|---|---|---|---|---|")

    def rng(s):
        return f"{int(s.min())}–{int(s.median())}–{int(s.max())}"

    def rngf(s):
        return f"{s.min():.2f}–{s.median():.2f}–{s.max():.2f}"

    def row(name, sub):
        if not len(sub):
            L.append(f"| {name} | 0 | — | — | — | — | 0 |")
            return
        nd = len(sub)
        ndone = sub["dataset"].isin(done).sum()
        L.append(f"| {name} | {nd} | {rng(sub['n'])} | {rng(sub['p'])} | "
                 f"{rngf(sub['pn_ratio'])} | "
                 f"{sub['class_balance'].min():.0f}–{sub['class_balance'].max():.0f} "
                 f"| {ndone} |")

    row("ALL", reg)
    for r in REGIME_LABELS:
        row(f"regime: {r}", reg[reg["regime"] == r])
    for mod in sorted(reg["modality"].dropna().unique()):
        row(f"modality: {mod}", reg[reg["modality"] == mod])
    L.append("")
    L.append("_Regime bins on p/n: p<=n (≤1), mild (1–3], strong (3–10], "
             "extreme (>10). '#done' = datasets with ≥1 completed PRIMARY cell._\n")


def table2(prim, L):
    L.append("## Table 2 — Per-model optimistic bias and significance "
             "(PRIMARY config)\n")
    L.append("| model | n datasets | mean bias | median | 95% range | "
             "%flat>nested | Wilcoxon p | Holm p | verdict |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    rows = []
    for m in MODELS:
        sub = prim[prim["model"] == m]
        b = sub["bias"].values
        flat, nested = sub["flat_auc"].values, sub["nested_auc"].values
        diff = flat - nested
        nz = diff[diff != 0]
        if len(nz) >= 6:
            p = wilcoxon(flat, nested, alternative="greater")[1]
        else:
            p = None
        rows.append([m, sub, b, p])
    raw = [r[3] for r in rows]
    have = [i for i, p in enumerate(raw) if p is not None]
    adj = [None] * len(rows)
    if have:
        a = holm([raw[i] for i in have])
        for j, i in enumerate(have):
            adj[i] = a[j]
    for r, ap in zip(rows, adj):
        m, sub, b, p = r
        if not len(b):
            L.append(f"| {m} | 0 | — | — | — | — | — | — | — |")
            continue
        lo, hi = np.quantile(b, 0.025), np.quantile(b, 0.975)
        verdict = ("**flat optimistic**" if (ap is not None and ap < 0.05)
                   else ("no sig." if p is not None else "n/a"))
        L.append(f"| {m} | {len(sub)} | {np.mean(b):+.4f} | {np.median(b):+.4f} "
                 f"| [{lo:+.4f}, {hi:+.4f}] | {100*np.mean(b>0):.1f}% | "
                 f"{('%.2e'%p) if p is not None else '—'} | "
                 f"{('%.2e'%ap) if ap is not None else '—'} | {verdict} |")
    L.append("")
    L.append("_Wilcoxon signed-rank (one-sided, flat>nested), paired across "
             "datasets; Holm correction over the 5 models._\n")


def table3(prim, L):
    L.append("## Table 3 — RQ3 mixed-effects regression of bias on regime "
             "(standardized)\n")
    findings, n_ds, n_cells = fit_rq3_quiet(prim)
    if findings is None:
        L.append(f"_Insufficient data ({n_ds} datasets / {n_cells} cells); "
                 f"populated once ≥8 datasets & ≥20 cells are complete._\n")
        return
    L.append(f"Model: `bias ~ z(log p/n) + z(log n) + z(|class_balance−0.5|) "
             f"+ C(model)`, random intercept per dataset (REML); "
             f"N={n_ds} datasets, {n_cells} cells.\n")
    L.append("| regime term | std. coefficient | std err | p | predicts bias? |")
    L.append("|---|---|---|---|---|")
    for c in ["log_pn", "log_n", "imbal"]:
        f = findings[c]
        if f["p"] < 0.05:
            v = f"**yes ({'↑' if f['coef']>0 else '↓'})**"
        else:
            v = "no (n.s.)"
        L.append(f"| {f['label']} | {f['coef']:+.4f} | {f['se']:.4f} | "
                 f"{f['p']:.3e} | {v} |")
    L.append("")
    L.append("_Standardized coefficients (predictors z-scored): magnitude is "
             "comparable across terms; sign gives direction of effect on "
             "optimistic bias. Model family is a fixed-effect control._\n")


def main():
    prim = load_primary()
    reg = load_regime()
    L = ["# Paper-ready Tables (auto-generated; READ-ONLY on cells)\n",
         f"_PRIMARY config: {prim['dataset'].nunique()}/50 datasets, "
         f"{len(prim)} cells analyzed._\n"]
    table1(reg, prim, L)
    table2(prim, L)
    table3(prim, L)
    with open(TABLES, "w") as f:
        f.write("\n".join(L))
    print(f"[tables written to] {TABLES}")
    print("\n".join(L[:2]))


if __name__ == "__main__":
    main()
