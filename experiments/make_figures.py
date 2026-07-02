"""
make_figures.py — this study figures (matplotlib Agg, 150 dpi).

Reads the merged parquet / sidecars (READ-ONLY) via aggregate.load helpers and
the inferential helpers in stats.py, then writes to figures/:

  (a) figA_bias_by_model.png     — bias-by-model bar, significance-marked
  (b) figB_bias_by_regime.png    — bias vs p/n regime (box + mean)
  (c) figC_friedman_cd.png       — Friedman average-rank / Nemenyi CD diagram
  (d) figD_rq3_coefplot.png      — RQ3 mixed-effects standardized coefficients
  (e) figE_bias_forest.png       — per-dataset bias forest (mean ± across models)
      figE2_flat_vs_nested.png   — flat-vs-nested AUC scatter (companion)

Robust to partial/growing data; deterministic. Run after aggregate.py:
    python3 experiments/make_figures.py
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

from aggregate import (ROOT, MODELS, REGIME_LABELS, build_merged, primary_mask)
from stats import fit_rq3_quiet, NEMENYI_Q05

FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

MODEL_COLORS = {"logreg": "#2c6fbb", "linsvm": "#5a9bd4", "rbfsvm": "#c0392b",
                "rf": "#27ae60", "xgb": "#16a085"}
REGIME_COLORS = {"p<=n": "#bdc3c7", "mild": "#7aa6d6", "strong": "#2c6fbb",
                 "extreme": "#1b3b6f"}


def load_primary():
    df = build_merged()
    prim = df[primary_mask(df)].copy()
    return prim if len(prim) else df


def _sig_star(p):
    if p is None or not np.isfinite(p):
        return ""
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else "ns"


# --------------------------------------------------------------------------- #
def fig_bias_by_model(prim):
    means, sds, stars = [], [], []
    present = [m for m in MODELS if (prim["model"] == m).any()]
    for m in present:
        sub = prim[prim["model"] == m]
        b = sub["bias"].values
        means.append(np.mean(b))
        sds.append(np.std(b, ddof=1) / np.sqrt(len(b)) if len(b) > 1 else 0)
        flat, nested = sub["flat_auc"].values, sub["nested_auc"].values
        diff = flat - nested
        nz = diff[diff != 0]
        p = wilcoxon(flat, nested, alternative="greater")[1] if len(nz) >= 6 else None
        stars.append(_sig_star(p))
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.arange(len(present))
    ax.bar(x, means, yerr=sds, capsize=4,
           color=[MODEL_COLORS.get(m, "#888") for m in present])
    ax.axhline(0, color="k", lw=0.8)
    for i, (mn, st) in enumerate(zip(means, stars)):
        ax.text(i, mn + (sds[i] if mn >= 0 else -sds[i]) + 0.0015,
                f"{mn:.3f}\n{st}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(present)
    ax.set_ylabel("mean optimistic bias  (flat AUC − nested AUC)")
    ax.set_title("Flat-vs-nested optimistic bias by model\n"
                 "(error bars = SEM; Wilcoxon  *p<.05  **p<.01  ***p<.001)",
                 fontsize=10)
    ax.margins(y=0.18)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "figA_bias_by_model.png"), dpi=150)
    plt.close()


def fig_bias_by_regime(prim):
    data, labels, colors = [], [], []
    for r in REGIME_LABELS:
        b = prim.loc[prim["regime"] == r, "bias"].values
        if len(b):
            data.append(b); labels.append(f"{r}\n(n={len(b)})")
            colors.append(REGIME_COLORS[r])
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bp = ax.boxplot(data, patch_artist=True, showmeans=True,
                    meanprops=dict(marker="D", markerfacecolor="white",
                                   markeredgecolor="black"))
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c); patch.set_alpha(0.7)
    ax.axhline(0, color="k", lw=0.8, ls=":")
    ax.set_xticklabels(labels)
    ax.set_xlabel("p/n regime"); ax.set_ylabel("optimistic bias")
    ax.set_title("Optimistic bias by dimensionality regime\n"
                 "(diamond = mean; all models, PRIMARY config)")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "figB_bias_by_regime.png"), dpi=150)
    plt.close()


def fig_friedman_cd(prim):
    piv = prim.pivot_table(index="dataset", columns="model", values="bias",
                           aggfunc="mean").reindex(columns=MODELS)
    complete = piv.dropna(axis=0, how="any")
    N, k = len(complete), len(MODELS)
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    if N < 5:
        ax.text(0.5, 0.5, f"Need ≥5 complete datasets for CD diagram\n"
                f"(have {N}); will populate as run finishes",
                ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
        plt.tight_layout(); plt.savefig(os.path.join(FIG, "figC_friedman_cd.png"), dpi=150)
        plt.close(); return
    ranks = complete[MODELS].rank(axis=1, ascending=False, method="average")
    avg = ranks.mean(axis=0).sort_values()
    q = NEMENYI_Q05.get(k)
    CD = q * np.sqrt(k * (k + 1) / (6.0 * N))
    order = list(avg.index)
    ys = np.arange(len(order))
    ax.scatter(avg.values, ys, color="#2c6fbb", zorder=3, s=45)
    for y, m in zip(ys, order):
        ax.text(avg[m] + 0.04, y, f"{avg[m]:.2f}", va="center", fontsize=8)
    best = avg.values[0]
    ax.axvspan(best, best + CD, color="#2c6fbb", alpha=0.10,
               label=f"CD = {CD:.2f}")
    ax.set_yticks(ys); ax.set_yticklabels(order)
    ax.set_xlabel("average rank by bias  (rank 1 = most optimistic)")
    ax.set_title(f"Friedman ranks + Nemenyi CD  (k={k}, N={N}, α=0.05)")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_xlim(avg.values[0] - 0.3, avg.values[-1] + 0.5)
    ax.invert_yaxis()
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "figC_friedman_cd.png"), dpi=150)
    plt.close()


def fig_rq3_coef(prim):
    findings, n_ds, n_cells = fit_rq3_quiet(prim)
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    if findings is None:
        ax.text(0.5, 0.5, f"RQ3 model needs ≥8 datasets/20 cells\n"
                f"(have {n_ds} datasets / {n_cells} cells)",
                ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
        plt.tight_layout(); plt.savefig(os.path.join(FIG, "figD_rq3_coefplot.png"), dpi=150)
        plt.close(); return
    keys = ["log_pn", "log_n", "imbal"]
    labels = [findings[k]["label"] for k in keys]
    coefs = [findings[k]["coef"] for k in keys]
    ses = [findings[k]["se"] for k in keys]
    ps = [findings[k]["p"] for k in keys]
    ys = np.arange(len(keys))
    colors = ["#c0392b" if p < 0.05 else "#95a5a6" for p in ps]
    ax.errorbar(coefs, ys, xerr=[1.96 * s for s in ses], fmt="o",
                color="black", ecolor="gray", capsize=4, zorder=2)
    ax.scatter(coefs, ys, color=colors, zorder=3, s=60)
    ax.axvline(0, color="k", lw=0.9)
    for y, c, p in zip(ys, coefs, ps):
        star = _sig_star(p)
        ax.text(c, y + 0.18, f"{c:+.4f} {star}", ha="center", fontsize=8)
    ax.set_yticks(ys); ax.set_yticklabels(labels)
    ax.set_xlabel("standardized coefficient on bias  (±95% CI)")
    ax.set_title(f"RQ3 mixed-effects regime coefficients\n"
                 f"(red = sig.; N={n_ds} datasets, {n_cells} cells)")
    ax.margins(y=0.25)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "figD_rq3_coefplot.png"), dpi=150)
    plt.close()


def fig_forest(prim):
    g = (prim.groupby("dataset")
            .agg(mean_bias=("bias", "mean"),
                 sd=("bias", "std"),
                 pn=("pn_ratio", "first"),
                 regime=("regime", "first"))
            .reset_index().sort_values("mean_bias"))
    g["sd"] = g["sd"].fillna(0.0)
    n = len(g)
    fig, ax = plt.subplots(figsize=(7.5, max(5, 0.20 * n)))
    ys = np.arange(n)
    cols = [REGIME_COLORS.get(str(r), "#888") for r in g["regime"]]
    ax.errorbar(g["mean_bias"], ys, xerr=g["sd"], fmt="none", ecolor="gray",
                alpha=0.6, capsize=2, zorder=1)
    ax.scatter(g["mean_bias"], ys, c=cols, s=22, zorder=2)
    ax.axvline(0, color="k", lw=0.8)
    ax.axvline(g["mean_bias"].mean(), color="#c0392b", ls="--", lw=1,
               label=f"grand mean {g['mean_bias'].mean():.3f}")
    ax.set_yticks(ys); ax.set_yticklabels(g["dataset"], fontsize=5.5)
    ax.set_xlabel("per-dataset mean bias across models (± SD)")
    ax.set_title(f"Per-dataset optimistic bias forest "
                 f"({n} datasets; color = p/n regime)")
    handles = [plt.Line2D([0], [0], marker="o", ls="", color=REGIME_COLORS[r],
               label=r) for r in REGIME_LABELS]
    handles.append(plt.Line2D([0], [0], color="#c0392b", ls="--", label="mean"))
    ax.legend(handles=handles, fontsize=7, loc="lower right")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "figE_bias_forest.png"), dpi=150)
    plt.close()


def fig_scatter(prim):
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    for m in MODELS:
        sub = prim[prim["model"] == m]
        if not len(sub):
            continue
        ax.scatter(sub["nested_auc"], sub["flat_auc"], s=18, alpha=0.7,
                   color=MODEL_COLORS.get(m, "#888"), label=m)
    lo = float(min(prim["nested_auc"].min(), prim["flat_auc"].min()))
    hi = float(max(prim["nested_auc"].max(), prim["flat_auc"].max()))
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.9, label="flat = nested")
    ax.set_xlabel("nested AUC (honest)"); ax.set_ylabel("flat AUC (optimistic)")
    ax.set_title("Flat vs nested AUC per cell\n(above diagonal = flat optimistic)")
    ax.legend(fontsize=7, loc="lower right")
    ax.set_aspect("equal", adjustable="box")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "figE2_flat_vs_nested.png"), dpi=150)
    plt.close()


def main():
    prim = load_primary()
    fig_bias_by_model(prim)
    fig_bias_by_regime(prim)
    fig_friedman_cd(prim)
    fig_rq3_coef(prim)
    fig_forest(prim)
    fig_scatter(prim)
    figs = sorted(f for f in os.listdir(FIG) if f.endswith(".png"))
    print(f"[figures written to] {FIG}")
    for f in figs:
        print("  -", f)


if __name__ == "__main__":
    main()
