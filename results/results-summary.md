# Results Summary  (auto-generated)

_Descriptive layer over PRIMARY (Full-model) config: 245 cells, 50/50 datasets, 5/5 models._
_(Full PRIMARY design = 50 datasets x 5 models = 250 cells; this run analyzes 245.)_

## RQ1/RQ2 — Overall optimistic bias (flat AUC − nested AUC)

- cells: **245**
- mean bias: **0.0275**  |  median: **0.0181**  |  std: 0.0266
- quantiles: 5%=0.0014, 25%=0.0080, 75%=0.0375, 95%=0.0825
- cells with bias > 0.01: **171** (69.8%)
- cells with bias > 0.03: **84** (34.3%)
- cells with bias > 0.05: **42** (17.1%)
- % cells where flat > nested (optimistic): **97.6%**

## RQ4 — Bias by model

| model | n cells | mean bias | median | std | %flat>nested | mean cost mult |
|---|---|---|---|---|---|---|
| logreg | 50 | 0.0337 | 0.0251 | 0.0242 | 100.0% | 2.39 |
| linsvm | 50 | 0.0335 | 0.0291 | 0.0242 | 100.0% | 2.56 |
| rbfsvm | 50 | 0.0519 | 0.0448 | 0.0293 | 100.0% | 2.87 |
| rf | 50 | 0.0084 | 0.0077 | 0.0066 | 96.0% | 3.64 |
| xgb | 45 | 0.0083 | 0.0063 | 0.0076 | 91.1% | 1.18 |

## RQ3 (descriptive) — Bias by p/n regime

Regime bins on p/n: p<=n (≤1), mild (1–3], strong (3–10], extreme (>10).

| regime | n cells | n datasets | mean bias | median | %flat>nested |
|---|---|---|---|---|---|
| p<=n | 25 | 5 | 0.0240 | 0.0229 | 100.0% |
| mild | 35 | 7 | 0.0281 | 0.0161 | 100.0% |
| strong | 138 | 28 | 0.0300 | 0.0204 | 97.1% |
| extreme | 47 | 10 | 0.0218 | 0.0139 | 95.7% |

## Per-dataset Full-model gap (mean bias across models, PRIMARY config)

_50 datasets; showing top-15 and bottom-5 by mean bias._

| dataset | n | p | p/n | regime | #models | mean bias | max bias |
|---|---|---|---|---|---|---|---|
| QIN-HEADNECK | 59 | 210 | 3.56 | strong | 5 | 0.0572 | 0.1040 |
| Keek2020 | 273 | 1322 | 4.84 | strong | 5 | 0.0546 | 0.1050 |
| Li2020 | 51 | 396 | 7.76 | strong | 5 | 0.0482 | 0.1208 |
| HCC-TACE-Seg | 84 | 420 | 5.00 | strong | 5 | 0.0474 | 0.1138 |
| Sasaki2019 | 138 | 587 | 4.25 | strong | 5 | 0.0457 | 0.0878 |
| Ramella2018 | 91 | 242 | 2.66 | mild | 5 | 0.0445 | 0.0859 |
| Arita2018 | 168 | 683 | 4.07 | strong | 5 | 0.0439 | 0.0852 |
| ISPY1 | 161 | 370 | 2.30 | mild | 5 | 0.0426 | 0.0780 |
| WORC-CRLM | 77 | 1015 | 13.18 | extreme | 5 | 0.0413 | 0.1206 |
| Colorectal-Liver-Metastases | 90 | 525 | 5.83 | strong | 5 | 0.0378 | 0.1052 |
| Ahn2021 | 114 | 108 | 0.95 | p<=n | 5 | 0.0372 | 0.0756 |
| Petrillo2023 | 128 | 851 | 6.65 | strong | 5 | 0.0359 | 0.0679 |
| Hosny2018B | 207 | 984 | 4.75 | strong | 5 | 0.0327 | 0.0659 |
| OcanaTienda2023 | 67 | 1130 | 16.87 | extreme | 5 | 0.0316 | 0.0935 |
| WORC-GIST | 245 | 1015 | 4.14 | strong | 5 | 0.0313 | 0.0631 |
| Hunter2023 | 520 | 1998 | 3.84 | strong | 5 | 0.0128 | 0.0308 |
| Granata2024 | 51 | 851 | 16.69 | extreme | 5 | 0.0127 | 0.0254 |
| Huang2023 | 212 | 855 | 4.03 | strong | 5 | 0.0116 | 0.0296 |
| LGG-1p19qDeletion | 159 | 2030 | 12.77 | extreme | 5 | 0.0112 | 0.0241 |
| Song2020 | 260 | 264 | 1.02 | mild | 5 | 0.0101 | 0.0181 |

_Full per-dataset table is in tables.md (Table 1 join) and results.parquet._


<!-- STATS-SECTION -->

### Wilcoxon signed-rank — flat vs nested, paired across datasets, per model (Holm-corrected)

Per dataset we pair the model's flat vs nested AUC (one pair/dataset). Positive bias = flat optimistic. Holm correction is over the 5 models.

| model | n datasets | mean bias | Wilcoxon W | p (one-sided) | Holm p | verdict |
|---|---|---|---|---|---|---|
| logreg | 50 | +0.0337 | 1275.0 | 8.88e-16 | 4.44e-15 | **flat significantly optimistic** |
| linsvm | 50 | +0.0335 | 1275.0 | 8.88e-16 | 4.44e-15 | **flat significantly optimistic** |
| rbfsvm | 50 | +0.0519 | 1275.0 | 8.88e-16 | 4.44e-15 | **flat significantly optimistic** |
| rf | 50 | +0.0084 | 1263.0 | 6.22e-14 | 1.24e-13 | **flat significantly optimistic** |
| xgb | 45 | +0.0083 | 972.0 | 1.30e-08 | 1.30e-08 | **flat significantly optimistic** |

### Friedman + Nemenyi critical difference over the 5 models (ranked by bias)

- complete datasets N = **45**, models k = 5
- Friedman chi-square = **110.009**, p = **7.246e-23** (models differ)
- Nemenyi CD = q·√(k(k+1)/6N) = 2.728·√(5·6/(6·45)) = **0.909** (α=0.05)

Average rank by bias (rank 1 = most optimistic / largest bias):

| model | avg rank | mean bias |
|---|---|---|
| rbfsvm | 1.622 | +0.0540 |
| logreg | 2.378 | +0.0351 |
| linsvm | 2.378 | +0.0345 |
| xgb | 4.289 | +0.0083 |
| rf | 4.333 | +0.0083 |

_Two models differ significantly if their average ranks differ by more than CD = 0.909._

### RQ3 — Linear mixed-effects regression (standardized coefficients)

Model:  bias ~ z(log p/n) + z(log n) + z(|class_balance−0.5|) + C(model), random intercept per dataset (statsmodels MixedLM, REML). Predictors are z-scored so the regime coefficients are directly comparable; the model fixed effect controls for the large model-family bias differences (pooling 5 families without it inflates the residual and masks the regime signal). A positive coefficient means that regime variable *increases* optimistic bias.

- datasets (groups): **50**, cells: **245**
- random-intercept variance (dataset): 0.00008, residual var: 0.00035

| term | std. coef | std err | z | p | predicts bias? |
|---|---|---|---|---|---|
| log(p/n) | -0.0017 | 0.0018 | -0.93 | 3.507e-01 | no (n.s.) |
| log(n) | -0.0037 | 0.0018 | -2.08 | 3.786e-02 | **yes (↓ decreases)** |
| |class_balance−0.5| | -0.0001 | 0.0017 | -0.05 | 9.573e-01 | no (n.s.) |
| (intercept) | +0.0336 | 0.0029 | — | — | baseline mean bias |

**Regime predictors of bias:** log(n).

### RQ3 — Robustness of the dimensionality null and the n effect

- **Collinearity:** VIF log(p/n)=1.09, log(n)=1.08, |bal-0.5|=1.03; corr(z log p/n, z log n) = -0.25 (no inflation).
- **Dimensionality as log p:** log p β=-0.0018 p=0.351; log n β=-0.0026 p=0.175.
- **Bivariate:** log p/n alone β=-0.0008 p=0.659; log n alone β=-0.0033 p=0.053.
- **model × log n interaction:** z_log_n β=+0.0006 p=0.829; z_log_n:C(model)[T.logreg] β=+0.0007 p=0.842; z_log_n:C(model)[T.rbfsvm] β=-0.0174 p=0.000; z_log_n:C(model)[T.rf] β=-0.0021 p=0.535; z_log_n:C(model)[T.xgb] β=-0.0015 p=0.688.
- **XGBoost excluded (200 cells):** log p/n β=-0.0014 p=0.503; log n β=-0.0041 p=0.048.
- **RBF-SVM excluded (195 cells):** the pooled log n effect vanishes: log n β=-0.0005 p=0.789; log p/n β=-0.0027 p=0.140. (Per-model, only the RBF-SVM has a non-null log n slope; the other four are indistinguishable from zero in magnitude.)
- **Coefficient resolution:** MDE@80% (2-sided α=.05) ≈ 0.0050 std units (both regime slopes near/below it). Practical log n effect over n=51→969: Δbias=-0.0160 AUC.
- **Equivalence of the p/n effect (TOST):** β=-0.0017 std (95% CI [-0.0052, +0.0018]); two one-sided tests against a smallest-effect-of-interest of ±0.005 std reject an effect larger than that (p_TOST=0.031) — the p/n effect is statistically bounded within a negligible band, not merely non-significant. Across the full observed p/n range (0.61→59.7) this is a bias change of -0.0077 AUC (95% CI [-0.0238, +0.0084]), against +0.0436 AUC for the model-family spread (RBF-SVM vs random forest): about 6x smaller at the point estimate, and below the family spread even at the confidence interval's adverse end.

### Power / minimum-detectable-effect (MDE) per model

Smallest paired mean bias detectable at 80% power, α=0.05 one-sided, given the observed paired SD and N datasets (MDE = (z_{0.8}+z_{0.95})·SD/√N). 'achieved power' is the power to detect the *observed* mean bias.

| model | N | mean bias | paired SD | MDE@80% | achieved power |
|---|---|---|---|---|---|
| logreg | 50 | +0.0337 | 0.0242 | 0.0085 | 1.00 |
| linsvm | 50 | +0.0335 | 0.0242 | 0.0085 | 1.00 |
| rbfsvm | 50 | +0.0519 | 0.0293 | 0.0103 | 1.00 |
| rf | 50 | +0.0084 | 0.0066 | 0.0023 | 1.00 |
| xgb | 45 | +0.0083 | 0.0076 | 0.0028 | 1.00 |

