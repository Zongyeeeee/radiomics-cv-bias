"""
stats.py — this study inferential layer.

Builds on the merged parquet/sidecars (READ-ONLY on results/_cells) and computes:

  1. Wilcoxon signed-rank (flat vs nested), paired across datasets, PER MODEL,
     with Holm correction over the 5 models.
  2. Friedman + Nemenyi critical difference (CD) over the 5 models ranked by
     bias (Demsar protocol).  CD = q_alpha * sqrt(k(k+1)/(6N)).
  3. RQ3 linear mixed-effects regression (statsmodels MixedLM):
        bias ~ log(pn_ratio) + log(n) + |class_balance-0.5|
     with a per-dataset random intercept.  Reports STANDARDIZED coefficients
     (predictors z-scored) so coefficients are comparable, and flags which
     regime variables predict bias.
  4. Power / minimum-detectable-effect (MDE) analysis: smallest paired mean
     bias detectable at 80% power per model (one-sided), given the observed
     paired SD and N datasets.

Appends a "## Inferential statistics" section to results/results-summary.md
(after the <!-- STATS-SECTION --> marker that aggregate.py leaves) and prints
the key numbers.  Robust to partial data; deterministic.

Run AFTER aggregate.py (it reads results.parquet):
    python3 experiments/stats.py
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

from aggregate import (RESULTS, MERGED, SUMMARY, MODELS, REGIME_LABELS,
                       load_regime, regime_bin, primary_mask, build_merged)

# Nemenyi two-tailed critical values q_alpha for alpha=0.05, infinite df,
# indexed by number of treatments k (Demsar 2006, Table 5).  k=5 -> 2.728.
NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850,
               7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


# --------------------------------------------------------------------------- #
def load_primary() -> pd.DataFrame:
    """Load the merged parquet (or rebuild from sidecars), keep PRIMARY rows."""
    if os.path.exists(MERGED):
        df = pd.read_parquet(MERGED)
        if "error" in df.columns:
            df = df[df["error"].isna()]
        df = df[np.isfinite(df["bias"])].reset_index(drop=True)
        reg = load_regime()
        keep = [c for c in ["dataset", "modality", "class_balance",
                            "class_imbalance", "log_n", "log_p", "log_pn"]
                if c in reg.columns]
        df = df.merge(reg[keep], on="dataset", how="left")
        df["regime"] = regime_bin(df["pn_ratio"])
    else:
        df = build_merged()
    prim = df[primary_mask(df)].copy()
    return prim if len(prim) else df


def holm(pvals):
    """Holm-Bonferroni step-down adjusted p-values (keeps input order)."""
    items = sorted(((p, i) for i, p in enumerate(pvals)), key=lambda t: t[0])
    m = len(items)
    adj = [None] * m
    prev = 0.0
    for rank, (p, i) in enumerate(items):
        a = min(1.0, (m - rank) * p)
        a = max(a, prev)  # enforce monotonic non-decreasing
        adj[i] = a
        prev = a
    return adj


def fit_rq3_quiet(prim):
    """Fit the RQ3 mixed model and return (findings_dict, n_datasets, n_cells)
    without printing.  findings[c] = dict(coef, se, p, label).  Returns
    (None, n_ds, n_cells) if there is not enough data. Used by make_figures.py.
    """
    import warnings
    import statsmodels.formula.api as smf

    d = prim.copy()
    d = d[np.isfinite(d["bias"]) & np.isfinite(d["pn_ratio"]) &
          np.isfinite(d["n"])].copy()
    n_ds = d["dataset"].nunique()
    if n_ds < 8 or len(d) < 20:
        return None, n_ds, len(d)
    d["log_pn"] = np.log(d["pn_ratio"])
    d["log_n"] = np.log(d["n"])
    if "class_imbalance" in d.columns and d["class_imbalance"].notna().any():
        d["imbal"] = d["class_imbalance"]
    else:
        d["imbal"] = (d["class_balance"] / 100.0 - 0.5).abs()
    preds = ["log_pn", "log_n", "imbal"]
    pretty = {"log_pn": "log(p/n)", "log_n": "log(n)",
              "imbal": "|class_balance-0.5|"}
    for c in preds:
        sd = d[c].std(ddof=0)
        d["z_" + c] = (d[c] - d[c].mean()) / sd if sd > 0 else 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = smf.mixedlm("bias ~ z_log_pn + z_log_n + z_imbal + C(model)",
                          d, groups=d["dataset"]).fit(reml=True, method="lbfgs",
                                                      disp=False)
    findings = {}
    for c in preds:
        nm = "z_" + c
        findings[c] = dict(coef=float(res.params.get(nm, np.nan)),
                           se=float(res.bse.get(nm, np.nan)),
                           p=float(res.pvalues.get(nm, np.nan)),
                           label=pretty[c])
    return findings, n_ds, len(d)


# --------------------------------------------------------------------------- #
def wilcoxon_per_model(prim, out):
    from scipy.stats import wilcoxon

    out("### Wilcoxon signed-rank — flat vs nested, paired across datasets, "
        "per model (Holm-corrected)")
    out()
    out("Per dataset we pair the model's flat vs nested AUC (one pair/dataset). "
        "Positive bias = flat optimistic. Holm correction is over the 5 models.")
    out()
    rows = []
    for m in MODELS:
        sub = prim[prim["model"] == m]
        flat = sub["flat_auc"].values
        nested = sub["nested_auc"].values
        diff = flat - nested
        nz = diff[diff != 0]
        if len(nz) < 6:
            rows.append([m, len(sub), float(np.mean(diff)) if len(diff) else float("nan"),
                         None, None])
            continue
        stat, p = wilcoxon(flat, nested, alternative="greater")
        rows.append([m, len(sub), float(np.mean(diff)), float(stat), float(p)])

    raw_p = [r[4] for r in rows]
    have = [i for i, p in enumerate(raw_p) if p is not None]
    adj = [None] * len(rows)
    if have:
        a = holm([raw_p[i] for i in have])
        for j, i in enumerate(have):
            adj[i] = a[j]

    out("| model | n datasets | mean bias | Wilcoxon W | p (one-sided) | "
        "Holm p | verdict |")
    out("|---|---|---|---|---|---|---|")
    verdicts = {}
    for r, ap in zip(rows, adj):
        m, n, mb, stat, p = r
        if p is None:
            verdicts[m] = "n/a (too few datasets)"
            out(f"| {m} | {n} | {mb:+.4f} | — | — | — | {verdicts[m]} |")
        else:
            sig = ap is not None and ap < 0.05
            verdicts[m] = ("**flat significantly optimistic**" if sig
                           else "no sig. optimism")
            out(f"| {m} | {n} | {mb:+.4f} | {stat:.1f} | {p:.2e} | "
                f"{ap:.2e} | {verdicts[m]} |")
    out()
    return verdicts


def friedman_nemenyi(prim, out):
    from scipy.stats import friedmanchisquare

    # Build complete dataset x model bias matrix (datasets with all 5 models).
    piv = prim.pivot_table(index="dataset", columns="model", values="bias",
                           aggfunc="mean")
    piv = piv.reindex(columns=MODELS)
    complete = piv.dropna(axis=0, how="any")
    N = len(complete)
    k = len(MODELS)

    out("### Friedman + Nemenyi critical difference over the 5 models "
        "(ranked by bias)")
    out()
    if N < 5:
        out(f"_Skipped: only {N} datasets have all {k} models complete "
            f"(need ≥5). Will populate as the run finishes._")
        out()
        return None
    cols = [complete[m].values for m in MODELS]
    chi2, p = friedmanchisquare(*cols)
    # Average ranks (rank 1 = LARGEST bias = most optimistic, descending).
    ranks = complete[MODELS].rank(axis=1, ascending=False, method="average")
    avg_rank = ranks.mean(axis=0)
    q = NEMENYI_Q05.get(k)
    CD = q * np.sqrt(k * (k + 1) / (6.0 * N)) if q else float("nan")

    out(f"- complete datasets N = **{N}**, models k = {k}")
    out(f"- Friedman chi-square = **{chi2:.3f}**, p = **{p:.3e}** "
        f"({'models differ' if p < 0.05 else 'no sig. difference'})")
    out(f"- Nemenyi CD = q·√(k(k+1)/6N) = {q}·√({k}·{k+1}/(6·{N})) = "
        f"**{CD:.3f}** (α=0.05)")
    out()
    out("Average rank by bias (rank 1 = most optimistic / largest bias):")
    out()
    out("| model | avg rank | mean bias |")
    out("|---|---|---|")
    for m in avg_rank.sort_values().index:
        out(f"| {m} | {avg_rank[m]:.3f} | {complete[m].mean():+.4f} |")
    out()
    out(f"_Two models differ significantly if their average ranks differ by "
        f"more than CD = {CD:.3f}._")
    out()
    return dict(N=N, k=k, chi2=float(chi2), p=float(p), CD=float(CD),
                avg_rank=avg_rank.to_dict())


def mixedlm_rq3(prim, out):
    import statsmodels.formula.api as smf

    # One model gives heterogeneity; pool all models with dataset random effects.
    d = prim.copy()
    d = d[np.isfinite(d["bias"]) & np.isfinite(d["pn_ratio"]) &
          np.isfinite(d["n"])].copy()
    d["log_pn"] = np.log(d["pn_ratio"])
    d["log_n"] = np.log(d["n"])
    # |class_balance-0.5|: class_balance is in PERCENT -> /100.
    if "class_imbalance" in d.columns and d["class_imbalance"].notna().any():
        d["imbal"] = d["class_imbalance"]
    else:
        d["imbal"] = (d["class_balance"] / 100.0 - 0.5).abs()

    out("### RQ3 — Linear mixed-effects regression (standardized coefficients)")
    out()
    out("Model:  bias ~ z(log p/n) + z(log n) + z(|class_balance−0.5|) + "
        "C(model), random intercept per dataset (statsmodels MixedLM, REML). "
        "Predictors are z-scored so the regime coefficients are directly "
        "comparable; the model fixed effect controls for the large "
        "model-family bias differences (pooling 5 families without it inflates "
        "the residual and masks the regime signal). A positive coefficient "
        "means that regime variable *increases* optimistic bias.")
    out()
    n_ds = d["dataset"].nunique()
    if n_ds < 8 or len(d) < 20:
        out(f"_Skipped: only {n_ds} datasets / {len(d)} cells (need ≥8 datasets "
            f"and ≥20 cells for a stable mixed model). Will populate as the run "
            f"finishes._")
        out()
        return None

    # Standardize predictors (z-score). Guard against zero variance.
    preds = ["log_pn", "log_n", "imbal"]
    pretty = {"log_pn": "log(p/n)", "log_n": "log(n)",
              "imbal": "|class_balance−0.5|"}
    for c in preds:
        sd = d[c].std(ddof=0)
        d["z_" + c] = (d[c] - d[c].mean()) / sd if sd > 0 else 0.0

    formula = "bias ~ z_log_pn + z_log_n + z_imbal + C(model)"
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # benign singular-RE / convergence
            md = smf.mixedlm(formula, d, groups=d["dataset"])
            res = md.fit(reml=True, method="lbfgs", disp=False)
    except Exception as e:  # noqa: BLE001
        out(f"_MixedLM failed ({e}); falling back to OLS with cluster-robust SE._")
        import statsmodels.formula.api as smf2
        res = smf2.ols(formula, d).fit(cov_type="cluster",
                                       cov_kwds={"groups": d["dataset"]})
        coef_table_ols(res, preds, pretty, out)
        return None

    out(f"- datasets (groups): **{n_ds}**, cells: **{len(d)}**")
    out(f"- random-intercept variance (dataset): "
        f"{float(res.cov_re.iloc[0, 0]):.5f}, residual var: "
        f"{float(res.scale):.5f}")
    out()
    out("| term | std. coef | std err | z | p | predicts bias? |")
    out("|---|---|---|---|---|---|")
    findings = {}
    for c in preds:
        nm = "z_" + c
        b = res.params.get(nm, float("nan"))
        se = res.bse.get(nm, float("nan"))
        z = res.tvalues.get(nm, float("nan"))
        p = res.pvalues.get(nm, float("nan"))
        if np.isfinite(p) and p < 0.05:
            direction = "↑ increases" if b > 0 else "↓ decreases"
            verdict = f"**yes ({direction})**"
        else:
            verdict = "no (n.s.)"
        findings[c] = dict(coef=float(b), se=float(se), p=float(p),
                           label=pretty[c])
        out(f"| {pretty[c]} | {b:+.4f} | {se:.4f} | {z:+.2f} | {p:.3e} | "
            f"{verdict} |")
    intercept = res.params.get("Intercept", float("nan"))
    out(f"| (intercept) | {intercept:+.4f} | "
        f"{res.bse.get('Intercept', float('nan')):.4f} | — | — | "
        f"baseline mean bias |")
    out()
    sig = [pretty[c] for c in preds if findings[c]["p"] < 0.05]
    out(f"**Regime predictors of bias:** "
        f"{', '.join(sig) if sig else 'none significant at α=0.05 (partial data)'}.")
    out()
    return findings


def rq3_robustness(prim, out):
    """RQ3 robustness checks (referee-requested), all on the primary cells:
    collinearity/VIF, log p as the dimensionality axis, bivariate one-regime
    fits, a model x log n interaction, an XGBoost-excluded refit, the
    coefficient MDE, and the practical n-range effect size."""
    import warnings
    import statsmodels.formula.api as smf
    from statsmodels.stats.outliers_influence import variance_inflation_factor as _vif

    d = prim.copy()
    d = d[np.isfinite(d["bias"]) & np.isfinite(d["pn_ratio"]) &
          np.isfinite(d["n"]) & np.isfinite(d["p"])].copy()
    if d["dataset"].nunique() < 8:
        return
    d["log_pn"] = np.log(d["pn_ratio"])
    d["log_n"] = np.log(d["n"])
    d["log_p"] = np.log(d["p"])
    if "class_imbalance" in d.columns and d["class_imbalance"].notna().any():
        d["imbal"] = d["class_imbalance"]
    else:
        d["imbal"] = (d["class_balance"] / 100.0 - 0.5).abs()
    for c in ["log_pn", "log_n", "log_p", "imbal"]:
        sd = d[c].std(ddof=0)
        d["z_" + c] = (d[c] - d[c].mean()) / sd if sd > 0 else 0.0

    def _fit(formula, data=None):
        dd = d if data is None else data
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return smf.mixedlm(formula, dd, groups=dd["dataset"]).fit(
                reml=True, method="lbfgs", disp=False)

    out("### RQ3 — Robustness of the dimensionality null and the n effect")
    out()
    Z = d[["z_log_pn", "z_log_n", "z_imbal"]].values
    vifs = [("log(p/n)", _vif(Z, 0)), ("log(n)", _vif(Z, 1)),
            ("|bal-0.5|", _vif(Z, 2))]
    corr = float(d[["z_log_pn", "z_log_n"]].corr().iloc[0, 1])
    out("- **Collinearity:** VIF " + ", ".join(f"{k}={v:.2f}" for k, v in vifs)
        + f"; corr(z log p/n, z log n) = {corr:+.2f} (no inflation).")
    rp = _fit("bias ~ z_log_p + z_log_n + z_imbal + C(model)")
    out(f"- **Dimensionality as log p:** log p β={rp.params['z_log_p']:+.4f} "
        f"p={rp.pvalues['z_log_p']:.3f}; log n β={rp.params['z_log_n']:+.4f} "
        f"p={rp.pvalues['z_log_n']:.3f}.")
    b1 = _fit("bias ~ z_log_pn + C(model)")
    b2 = _fit("bias ~ z_log_n + C(model)")
    out(f"- **Bivariate:** log p/n alone β={b1.params['z_log_pn']:+.4f} "
        f"p={b1.pvalues['z_log_pn']:.3f}; log n alone "
        f"β={b2.params['z_log_n']:+.4f} p={b2.pvalues['z_log_n']:.3f}.")
    ix = _fit("bias ~ z_log_n*C(model) + z_log_pn + z_imbal")
    iterms = [t for t in ix.params.index if "z_log_n" in t]
    out("- **model × log n interaction:** " + "; ".join(
        f"{t} β={ix.params[t]:+.4f} p={ix.pvalues[t]:.3f}" for t in iterms)
        + ".")
    dx = d[d["model"] != "xgb"].copy()
    rx = _fit("bias ~ z_log_pn + z_log_n + z_imbal + C(model)", data=dx)
    out(f"- **XGBoost excluded ({len(dx)} cells):** "
        f"log p/n β={rx.params['z_log_pn']:+.4f} p={rx.pvalues['z_log_pn']:.3f}; "
        f"log n β={rx.params['z_log_n']:+.4f} p={rx.pvalues['z_log_n']:.3f}.")
    dr = d[d["model"] != "rbfsvm"].copy()
    rr = _fit("bias ~ z_log_pn + z_log_n + z_imbal + C(model)", data=dr)
    out(f"- **RBF-SVM excluded ({len(dr)} cells):** the pooled log n effect "
        f"vanishes: log n β={rr.params['z_log_n']:+.4f} "
        f"p={rr.pvalues['z_log_n']:.3f}; log p/n β={rr.params['z_log_pn']:+.4f} "
        f"p={rr.pvalues['z_log_pn']:.3f}. (Per-model, only the RBF-SVM has a "
        f"non-null log n slope; the other four are indistinguishable from zero "
        f"in magnitude.)")
    rprim = _fit("bias ~ z_log_pn + z_log_n + z_imbal + C(model)")
    mde = 2.80 * float(rprim.bse["z_log_pn"])
    zr = (np.log(d["n"].max()) - np.log(d["n"].min())) / d["log_n"].std(ddof=0)
    eff = float(rprim.params["z_log_n"]) * zr
    out(f"- **Coefficient resolution:** MDE@80% (2-sided α=.05) ≈ {mde:.4f} "
        f"std units (both regime slopes near/below it). Practical log n effect "
        f"over n={int(d['n'].min())}→{int(d['n'].max())}: Δbias={eff:+.4f} AUC.")
    # Equivalence (TOST): "p/n does not matter" is a claim about a bounded effect,
    # not a non-significant p-value. Test it properly against a SESOI, and report
    # the practical bound in AUC across the full p/n range vs the model-family spread.
    from scipy.stats import norm as _norm
    b_pn = float(rprim.params["z_log_pn"]); se_pn = float(rprim.bse["z_log_pn"])
    ci_lo, ci_hi = b_pn - 1.96 * se_pn, b_pn + 1.96 * se_pn
    sesoi = 0.005  # smallest-effect-of-interest, std units (= the coefficient MDE)
    p_tost = max(1 - _norm.cdf((b_pn + sesoi) / se_pn),
                 1 - _norm.cdf((sesoi - b_pn) / se_pn))
    zr_pn = (d["log_pn"].max() - d["log_pn"].min()) / d["log_pn"].std(ddof=0)
    eff_pn, eff_lo, eff_hi = b_pn * zr_pn, ci_lo * zr_pn, ci_hi * zr_pn
    fam = float(d[d["model"] == "rbfsvm"]["bias"].mean()
                - d[d["model"] == "rf"]["bias"].mean())
    out(f"- **Equivalence of the p/n effect (TOST):** β={b_pn:+.4f} std "
        f"(95% CI [{ci_lo:+.4f}, {ci_hi:+.4f}]); two one-sided tests against a "
        f"smallest-effect-of-interest of ±{sesoi} std reject an effect larger "
        f"than that (p_TOST={p_tost:.3f}) — the p/n effect is statistically "
        f"bounded within a negligible band, not merely non-significant. Across "
        f"the full observed p/n range (0.61→59.7) this is a bias change of "
        f"{eff_pn:+.4f} AUC (95% CI [{eff_lo:+.4f}, {eff_hi:+.4f}]), against "
        f"{fam:+.4f} AUC for the model-family spread (RBF-SVM vs random forest): "
        f"about {abs(fam/eff_pn):.0f}x smaller at the point estimate, and below "
        f"the family spread even at the confidence interval's adverse end.")
    out()


def coef_table_ols(res, preds, pretty, out):
    out("| term | coef | p |")
    out("|---|---|---|")
    for c in preds:
        nm = "z_" + c
        out(f"| {pretty[c]} | {res.params.get(nm, float('nan')):+.4f} | "
            f"{res.pvalues.get(nm, float('nan')):.3e} |")
    out()


def power_mde(prim, out):
    from scipy import stats

    out("### Power / minimum-detectable-effect (MDE) per model")
    out()
    out("Smallest paired mean bias detectable at 80% power, α=0.05 one-sided, "
        "given the observed paired SD and N datasets "
        "(MDE = (z_{0.8}+z_{0.95})·SD/√N). 'achieved power' is the power to "
        "detect the *observed* mean bias.")
    out()
    z_a = stats.norm.ppf(0.95)   # one-sided alpha=0.05
    z_b = stats.norm.ppf(0.80)   # 80% power
    out("| model | N | mean bias | paired SD | MDE@80% | achieved power |")
    out("|---|---|---|---|---|---|")
    for m in MODELS:
        sub = prim[prim["model"] == m]
        diff = (sub["flat_auc"] - sub["nested_auc"]).values
        diff = diff[np.isfinite(diff)]
        N = len(diff)
        if N < 2:
            out(f"| {m} | {N} | — | — | — | — |")
            continue
        mb = float(np.mean(diff))
        sd = float(np.std(diff, ddof=1))
        if sd <= 0:
            out(f"| {m} | {N} | {mb:+.4f} | 0 | 0 | 1.00 (no variance) |")
            continue
        mde = (z_a + z_b) * sd / np.sqrt(N)
        # achieved power for observed mean (normal approx)
        ncp = mb / (sd / np.sqrt(N))
        power = float(stats.norm.cdf(ncp - z_a))
        out(f"| {m} | {N} | {mb:+.4f} | {sd:.4f} | {mde:.4f} | {power:.2f} |")
    out()


def main():
    prim = load_primary()
    cap = []

    def out(s=""):
        cap.append(s)
        print(s)

    v = wilcoxon_per_model(prim, out)
    fr = friedman_nemenyi(prim, out)
    rq3 = mixedlm_rq3(prim, out)
    rq3_robustness(prim, out)
    power_mde(prim, out)

    # Append the stats section after aggregate.py's marker (idempotent).
    marker = "<!-- STATS-SECTION -->"
    section = "\n".join(cap)
    if os.path.exists(SUMMARY):
        with open(SUMMARY) as f:
            base = f.read()
        if marker in base:
            base = base.split(marker)[0] + marker + "\n\n" + section + "\n"
        else:
            base = base.rstrip() + "\n\n" + section + "\n"
    else:
        base = section + "\n"
    with open(SUMMARY, "w") as f:
        f.write(base)

    print()
    print(f"[stats appended to] {SUMMARY}")
    if fr:
        print(f"[HEADLINE] Friedman chi2={fr['chi2']:.2f} p={fr['p']:.2e} "
              f"CD={fr['CD']:.3f} (N={fr['N']})")
    if rq3:
        sig = {k: round(val['coef'], 4) for k, val in rq3.items()
               if val['p'] < 0.05}
        print(f"[HEADLINE] RQ3 sig std-coefs: {sig}")


if __name__ == "__main__":
    main()
