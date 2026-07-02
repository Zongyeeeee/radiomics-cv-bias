# Paper-ready Tables (auto-generated; READ-ONLY on cells)

_PRIMARY config: 50/50 datasets, 245 cells analyzed._

## Table 1 — Dataset regime summary (radMLBench, 50 datasets)

| group | datasets | n (min–med–max) | p (min–med–max) | p/n (min–med–max) | class-balance % (min–max) | #done |
|---|---|---|---|---|---|---|
| ALL | 50 | 51–147–969 | 105–851–11165 | 0.61–4.63–59.71 | 14–89 | 50 |
| regime: p<=n | 5 | 114–144–261 | 105–105–225 | 0.61–0.77–0.95 | 16–66 | 5 |
| regime: mild | 7 | 91–150–773 | 105–242–1015 | 1.02–1.33–2.66 | 27–77 | 7 |
| regime: strong | 28 | 51–175–969 | 192–851–4060 | 3.05–4.80–8.90 | 14–84 | 28 |
| regime: extreme | 10 | 51–91–418 | 851–2030–11165 | 10.68–16.78–59.71 | 42–89 | 10 |
| modality: CT | 22 | 70–155–520 | 105–851–1998 | 0.61–4.63–13.18 | 14–84 | 22 |
| modality: MRI | 24 | 51–154–969 | 108–933–11165 | 0.86–5.23–59.71 | 31–89 | 24 |
| modality: PET/CT | 4 | 59–117–255 | 105–210–3850 | 0.73–2.93–15.10 | 16–75 | 4 |

_Regime bins on p/n: p<=n (≤1), mild (1–3], strong (3–10], extreme (>10). '#done' = datasets with ≥1 completed PRIMARY cell._

## Table 2 — Per-model optimistic bias and significance (PRIMARY config)

| model | n datasets | mean bias | median | 95% range | %flat>nested | Wilcoxon p | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|
| logreg | 50 | +0.0337 | +0.0251 | [+0.0076, +0.0993] | 100.0% | 8.88e-16 | 4.44e-15 | **flat optimistic** |
| linsvm | 50 | +0.0335 | +0.0291 | [+0.0027, +0.0872] | 100.0% | 8.88e-16 | 4.44e-15 | **flat optimistic** |
| rbfsvm | 50 | +0.0519 | +0.0448 | [+0.0092, +0.1191] | 100.0% | 8.88e-16 | 4.44e-15 | **flat optimistic** |
| rf | 50 | +0.0084 | +0.0077 | [-0.0007, +0.0187] | 96.0% | 6.22e-14 | 1.24e-13 | **flat optimistic** |
| xgb | 45 | +0.0083 | +0.0063 | [-0.0005, +0.0264] | 91.1% | 1.30e-08 | 1.30e-08 | **flat optimistic** |

_Wilcoxon signed-rank (one-sided, flat>nested), paired across datasets; Holm correction over the 5 models._

## Table 3 — RQ3 mixed-effects regression of bias on regime (standardized)

Model: `bias ~ z(log p/n) + z(log n) + z(|class_balance−0.5|) + C(model)`, random intercept per dataset (REML); N=50 datasets, 245 cells.

| regime term | std. coefficient | std err | p | predicts bias? |
|---|---|---|---|---|
| log(p/n) | -0.0017 | 0.0018 | 3.507e-01 | no (n.s.) |
| log(n) | -0.0037 | 0.0018 | 3.786e-02 | **yes (↓)** |
| |class_balance-0.5| | -0.0001 | 0.0017 | 9.573e-01 | no (n.s.) |

_Standardized coefficients (predictors z-scored): magnitude is comparable across terms; sign gives direction of effect on optimistic bias. Model family is a fixed-effect control._
