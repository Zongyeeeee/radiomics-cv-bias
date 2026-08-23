# Hyperparameter-tuning optimism in radiomics evaluation — code & data artifact

Reproducible artifact for the paper *"Most of the apparent benefit of a larger hyperparameter search in radiomics is optimism: a leakage-free, per-model-family measurement of flat-versus-nested cross-validation across 50 public datasets."*

It measures the **flat-versus-nested cross-validation optimistic bias attributable to hyperparameter tuning alone** (feature preprocessing held strictly leakage-free) across 50 public radiomics datasets (radMLBench) × 5 classifiers × 2 grid sizes, on identical canonical folds verified by a planted-leak unit test.

**Headline:** most of the apparent benefit of searching a *larger* hyperparameter grid is optimism, not real improvement — enlarging the grid raises the flat estimate by +0.013 AUC but the honest nested estimate by only +0.003, so ~79% of the "search harder, do better" gain is selection optimism a held-out estimate never realises (the radiomics instance of "overtuning"). The optimism is strongly **model-family dependent** — kernel/linear classifiers ≫ tree ensembles, significant under pairwise between-family Holm-corrected tests.

**Scope (stated honestly):** the tuning component measured here is, by design, the *smaller* of the two analytical-inflation sources in radiomics. Feature-selection leakage is the larger term, decomposed with a factorial ground-truth design by [García-Hidalgo et al., *Eur. J. Radiol.* 2026;201:112890](https://doi.org/10.1016/j.ejrad.2026.112890); this study holds it fixed and does not re-claim it, nor the sample-size-vs-dimensionality question that work already answers. This artifact is a leakage-controlled, per-family complement to that literature.

## Layout
- `experiments/` — all code: `cv_estimator.py` (flat/nested estimator + leakage-free pipelines), `run_study.py` (primary run), `run_grid_ablation.py` (grid-size ablation), `aggregate.py` / `stats.py` / `grid_ablation_stats.py` / `reframe_analyses.py` / `make_figures.py` / `make_tables.py` (analysis), `metadata.py`, `test_no_leakage.py` (leakage + determinism unit tests).
- `results/` — generated outputs (per-cell parquet sidecars in `results/_cells/`, `results-summary.md`, `tables.md`); fully regenerable.
- `figures/` — generated figures.
- `Makefile`, `requirements.txt` — one-command regeneration and the pinned environment.

## Reproduce (CPU only, no GPU)
```bash
pip install -r requirements.txt   # radMLBench 1.1, scikit-learn 1.7.2, ... (Python 3.12)
make          # regenerate every result, figure and table from the deposited per-cell outputs
make test     # leakage + determinism unit tests
make study    # (long, ~days) re-run the full primary study + grid ablation from scratch
```
Determinism is fixed by a single seed (`seed=0`) and the benchmark's canonical `getCVSplits` folds; the software environment — **including `radMLBench==1.1`, which fixes both the datasets and the folds** — is version-pinned in `requirements.txt`.

## Data
[radMLBench](https://github.com/aydindemircioglu/radMLBench) (Demircioğlu, *Computers in Biology and Medicine*, 2024): 50 public radiomics datasets, binary clinical outcomes, no login. `pip install radMLBench==1.1`.

## License
Code released under the MIT License (see `LICENSE`).

## Citation
*(Add on publication.)*
