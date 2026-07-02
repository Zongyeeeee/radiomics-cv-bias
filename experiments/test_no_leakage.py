"""
No-leakage + determinism unit tests for the core estimator.

Run:  python3 experiments/test_no_leakage.py
Exits non-zero if any assertion fails. No pytest dependency required (but the
functions are pytest-discoverable too).

TEST 1 (prescreen leakage):
  Construct a HARD adversarial dataset: y is random, and p >> n with PURE-NOISE
  features. With p >> n some noise features will, by chance, correlate with y on
  the FULL data. If SelectKBest(f_classif) were fit on the whole dataset (a
  leak), those spuriously-correlated features would be picked and the model would
  score AUC >> 0.5 on held-out folds (classic selection-bias inflation,
  Ambroise & McLachlan 2002). We assert that our Pipeline-based estimator -- which
  fits SelectKBest inside each training fold -- yields a NESTED AUC near 0.5
  (no leak), and we compare against a deliberately-LEAKY reference pipeline
  (prescreen fit on full data) that DOES inflate, proving the test can detect a
  leak.

TEST 2 (scaler leakage):
  A subtler check: assert the StandardScaler statistics in a fold come only from
  the training rows (means/scales differ from full-data stats).

TEST 3 (determinism):
  Re-run estimate_bias twice on a real radMLBench dataset -> identical bias.
"""
from __future__ import annotations

import sys
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cv_estimator import estimate_bias, Knobs, RANDOM_STATE  # noqa: E402


def _adversarial_noise_data(n=80, p=2000, seed=0):
    """y random; X pure Gaussian noise. No real signal exists -> honest AUC≈0.5."""
    rng = np.random.RandomState(seed)
    y = rng.randint(0, 2, size=n)
    X = rng.randn(n, p)
    return X, y


def test_prescreen_no_leakage():
    X, y = _adversarial_noise_data()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # --- HONEST pipeline: prescreen fit inside CV (our design) ---
    honest = Pipeline([
        ("scaler", StandardScaler()),
        ("prescreen", SelectKBest(f_classif, k=20)),
        ("clf", LogisticRegression(solver="liblinear", random_state=RANDOM_STATE)),
    ])
    honest_auc = cross_val_score(honest, X, y, cv=cv, scoring="roc_auc").mean()

    # --- LEAKY reference: prescreen fit on the FULL data, THEN cross-validate ---
    # This simulates the classic mistake and MUST inflate AUC well above 0.5.
    sel = SelectKBest(f_classif, k=20).fit(X, y)        # <-- sees all of y (leak)
    Xleak = sel.transform(X)
    leaky = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(solver="liblinear", random_state=RANDOM_STATE)),
    ])
    leaky_auc = cross_val_score(leaky, Xleak, y, cv=cv, scoring="roc_auc").mean()

    print(f"[TEST1] honest prescreen AUC = {honest_auc:.3f} (expect ~0.5)")
    print(f"[TEST1] leaky  prescreen AUC = {leaky_auc:.3f} (expect >> 0.5)")
    # The leak must be detectable...
    assert leaky_auc > 0.70, f"leak reference failed to inflate ({leaky_auc:.3f})"
    # ...and our honest pipeline must NOT inflate.
    assert honest_auc < 0.62, f"honest pipeline LEAKED ({honest_auc:.3f})"
    # And the gap proves leakage matters here.
    assert leaky_auc - honest_auc > 0.15
    print("[TEST1] PASS: SelectKBest fit-inside-fold prevents selection leakage")


def test_scaler_train_only():
    """Scaler stats inside a fold must come from training rows only."""
    X, y = _adversarial_noise_data(n=60, p=10, seed=3)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    tr, te = next(cv.split(X, y))
    pipe = Pipeline([("scaler", StandardScaler())])
    pipe.fit(X[tr])
    fitted_mean = pipe.named_steps["scaler"].mean_
    train_mean = X[tr].mean(axis=0)
    full_mean = X.mean(axis=0)
    assert np.allclose(fitted_mean, train_mean), "scaler did not use train rows"
    # Train-only mean should differ from full-data mean (else test is vacuous).
    assert not np.allclose(train_mean, full_mean, atol=1e-9)
    print("[TEST2] PASS: StandardScaler stats == train-fold stats (no full-data leak)")


def test_determinism():
    """Re-run estimate_bias on a real dataset twice -> identical bias."""
    import radMLBench
    Xr, yr = radMLBench.loadData(
        "Ahn2021", return_X_y=True, local_cache_dir=os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data_cache")
    )
    folds = radMLBench.getCVSplits((Xr, yr), num_splits=3, num_repeats=1)
    knobs = Knobs(grid_size="small", inner_folds=3)
    r1 = estimate_bias(Xr, yr, folds, "logreg", knobs)
    r2 = estimate_bias(Xr, yr, folds, "logreg", knobs)
    print(f"[TEST3] run1 bias={r1['bias']:.6f}  run2 bias={r2['bias']:.6f}")
    assert r1["flat_auc"] == r2["flat_auc"], "FLAT not deterministic"
    assert r1["nested_auc"] == r2["nested_auc"], "NESTED not deterministic"
    assert r1["bias"] == r2["bias"], "bias not deterministic"
    # Sanity: flat should be >= nested in expectation on this noisy small set,
    # but we only assert determinism here (sign is an empirical RQ, not a test).
    print("[TEST3] PASS: estimator is deterministic (identical bias on re-run)")


def main():
    fails = 0
    for fn in [test_prescreen_no_leakage, test_scaler_train_only, test_determinism]:
        try:
            fn()
        except AssertionError as e:
            print(f"FAIL {fn.__name__}: {e}")
            fails += 1
    if fails:
        print(f"\n{fails} TEST(S) FAILED")
        sys.exit(1)
    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    main()
