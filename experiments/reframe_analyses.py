import pandas as pd, numpy as np
from scipy.stats import wilcoxon
from itertools import combinations
from statsmodels.stats.multitest import multipletests
from collections import Counter
import os

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
df = pd.read_parquet(f"{R}/results.parquet")
reg = pd.read_parquet(f"{R}/dataset_regime.parquet")
MODELS = ['logreg','linsvm','rbfsvm','rf','xgb']
prim = df[df.grid_size == 'large'].copy()   # primary = large grid
print("PRIMARY:", prim.shape, dict(prim.model.value_counts()))

print("\n===== 1. CORRECTED MECHANISM: E[max of m N(0,1)] =====")
rng = np.random.default_rng(0)
Z = rng.standard_normal((3_000_000, 25))
for m in [12, 13, 25]:
    print(f"  E[max of {m}] = {Z[:, :m].max(1).mean():.3f}")
print(f"  paper says '~ x m=13' => 13 vs 1.667 => overstates ~{13/1.667:.1f}x")
print(f"  doubling grid 13->25 raises expected max by ~{Z[:,:25].max(1).mean()/Z[:,:13].max(1).mean():.2f}x (R2: 1.21)")

print("\n===== 2. GRID-SIZE ASYMMETRY (paired small vs large) =====")
piv = df.pivot_table(index=['dataset','model'], columns='grid_size', values=['flat_auc','nested_auc']).dropna()
fd = piv[('flat_auc','large')] - piv[('flat_auc','small')]
nd = piv[('nested_auc','large')] - piv[('nested_auc','small')]
print(f"  paired cells = {len(piv)}")
print(f"  mean FLAT delta (small->large)   = {fd.mean():+.4f}")
print(f"  mean NESTED delta (small->large) = {nd.mean():+.4f}")
print(f"  % of 'gain from searching harder' that is flat-only optimism = {100*(fd.mean()-nd.mean())/fd.mean():.0f}%")

print("\n===== 3. FLAT-FAMILY-SELECTION (does flat pick the same model as honest nested?) =====")
agree = total = e01 = e03 = 0; costs = []; fp = []; npk = []
for ds, g in prim.groupby('dataset'):
    g = g.dropna(subset=['flat_auc','nested_auc'])
    if len(g) < 2: continue
    total += 1
    fb = g.loc[g.flat_auc.idxmax()]; nb = g.loc[g.nested_auc.idxmax()]
    fp.append(fb.model); npk.append(nb.model)
    if fb.model == nb.model: agree += 1
    c = nb.nested_auc - fb.nested_auc; costs.append(c)
    e01 += c > 0.01; e03 += c > 0.03
print(f"  agreement flat-pick == nested-pick: {agree}/{total} = {100*agree/total:.0f}%  (chance ~20%)")
print(f"  mean honest cost of following flat's pick = {np.mean(costs):+.4f} AUC; >0.01 on {e01}/{total}, >0.03 on {e03}/{total}")
print(f"  flat picks:   {dict(Counter(fp))}")
print(f"  nested picks: {dict(Counter(npk))}")

print("\n===== 4. PHANTOM SIGNAL: datasets where honest nested finds ~no signal =====")
mx = prim.groupby('dataset').nested_auc.max()
for thr in [0.55, 0.56, 0.58, 0.60]:
    nd_ = mx[mx <= thr].index.tolist()
    print(f"  max-nested <= {thr}: {len(nd_)} datasets")
null_ds = mx[mx <= 0.55].index.tolist()
sub = prim[prim.dataset.isin(null_ds)]
print(f"  NULL datasets (<=0.55): {null_ds}")
print(sub[['dataset','model','flat_auc','nested_auc','bias']].round(3).to_string(index=False))
hib = prim[prim.bias > 0.05]
print(f"  cells with bias>0.05: total {len(hib)}, on null datasets {len(hib[hib.dataset.isin(null_ds)])} "
      f"= {100*len(hib[hib.dataset.isin(null_ds)])/max(len(hib),1):.0f}%  (null datasets are {len(null_ds)}/50 = {100*len(null_ds)/50:.0f}% of collection)")
print("  per-family mean bias on null datasets:", sub.groupby('model').bias.mean().round(3).to_dict())

print("\n===== 5. PER-FAMILY BIAS: n<=150 vs all-cohort =====")
for mdl in MODELS:
    gm = prim[prim.model == mdl]; sm = gm[gm.n <= 150]
    print(f"  {mdl:7s}: all {gm.bias.mean():+.4f} (N={len(gm)}) | n<=150 {sm.bias.mean():+.4f} (N={len(sm)})")

print("\n===== 6. TREE GAP >0.01 fraction (R2: ~38-40%) =====")
for mdl in ['rf','xgb']:
    gm = prim[prim.model == mdl]
    print(f"  {mdl}: {(gm.bias>0.01).sum()}/{len(gm)} = {100*(gm.bias>0.01).mean():.0f}% exceed 0.01; "
          f"max {gm.bias.max():+.4f} = {gm.bias.max()/0.01:.1f}x the 0.01 bound")

print("\n===== 7. BETWEEN-FAMILY Wilcoxon + Holm (per-dataset bias) =====")
wide = prim.pivot_table(index='dataset', columns='model', values='bias')
pairs = []; pv = []
for a, b in combinations(MODELS, 2):
    s = wide[[a,b]].dropna()
    if len(s) < 5: continue
    st, p = wilcoxon(s[a], s[b]); pairs.append(f"{a} vs {b}"); pv.append(p)
rej, padj, _, _ = multipletests(pv, method='holm')
for pr, p, pa, r in zip(pairs, pv, padj, rej):
    print(f"  {pr:16s}: p={p:.2e}  Holm={pa:.2e}  {'SIG' if r else 'ns'}")

print("\n===== 8. TABLE 1 CAPTION: majority-class vs positive-class =====")
cb = reg['class_balance']
print(f"  datasets with class_balance (%) < 50: {(cb<50).sum()}/50  (if MAJORITY-class, all would be >=50)")
print(f"  range: {cb.min()}-{cb.max()}; matches pos_frac? corr={np.corrcoef(cb, reg['pos_frac_empirical']*100)[0,1]:.3f}")
