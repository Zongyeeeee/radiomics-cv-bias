"""
Core flat-vs-nested optimistic-bias estimator.

================================================================================
ESTIMANDS (computed on the SAME canonical outer folds from getCVSplits):

  NESTED (honest):
    For each outer fold (train_idx, test_idx):
      - Run an INNER stratified CV hyperparameter search on the OUTER-TRAIN data
        only (the test fold is never seen).
      - Refit the best config on all of outer-train.
      - Score AUC on outer-test.
    NESTED estimate = mean of outer-test AUCs over all outer folds.

  FLAT (optimistic -- "select-then-report-its-own-CV-score"):
    Run a SINGLE hyperparameter search whose CV uses exactly the SAME outer folds
    over the WHOLE dataset. For each candidate config, the search produces a mean
    outer-CV AUC. Pick the config that MAXIMIZES that mean outer-CV AUC, and
    REPORT that maximized value. Because the reported number is the maximum over
    configs of the very score being reported, it is optimistically biased
    (Cawley & Talbot 2010; Varma & Simon 2006).

  bias = FLAT - NESTED   (per dataset, per model)

================================================================================
LEAKAGE CONTROL:
  ALL preprocessing -- StandardScaler and an OPTIONAL univariate pre-screen
  (SelectKBest / f_classif) -- lives INSIDE an sklearn Pipeline. The Pipeline is
  cloned and fit only on the training rows of each (inner or outer) fold, so the
  scaler means/variances and the SelectKBest scores are computed from training
  data only. Verified by experiments/test_no_leakage.py.

Determinism: fixed RANDOM_STATE everywhere; canonical getCVSplits folds.
CPU-only: xgboost tree_method='hist', n_jobs=1; SVC/LogReg single-threaded.
================================================================================
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Enable HalvingGridSearchCV (experimental import gate required in sklearn 1.7).
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.model_selection import (
    HalvingGridSearchCV,
    GridSearchCV,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    balanced_accuracy_score,
    average_precision_score,
    brier_score_loss,
)
from xgboost import XGBClassifier

RANDOM_STATE = 42

# Silence convergence chatter from liblinear / tiny folds; results are unaffected
# and we keep determinism. (We do NOT silence anything that changes numbers.)
warnings.filterwarnings("ignore", message=".*ConvergenceWarning.*")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")


# ---------------------------------------------------------------------------
# Model + grid registry. Each entry builds (estimator, param_grid) for a given
# grid size. Grids are deliberately capped; HalvingGridSearchCV prunes them.
# The estimator is ALWAYS the final step "clf" of a Pipeline assembled later, so
# grid keys are prefixed "clf__".
# ---------------------------------------------------------------------------
def _logreg(grid_size: str):
    est = LogisticRegression(
        solver="liblinear", penalty="l2", max_iter=2000,
        random_state=RANDOM_STATE,
    )
    if grid_size == "small":
        grid = {"clf__C": [0.01, 0.1, 1.0, 10.0]}
    else:
        grid = {"clf__C": np.logspace(-3, 3, 13).tolist()}
    return est, grid


def _linsvm(grid_size: str):
    # Linear SVM via SVC(kernel='linear', probability via decision_function).
    est = SVC(kernel="linear", probability=False, random_state=RANDOM_STATE)
    if grid_size == "small":
        grid = {"clf__C": [0.01, 0.1, 1.0, 10.0]}
    else:
        grid = {"clf__C": np.logspace(-3, 3, 13).tolist()}
    return est, grid


def _rbfsvm(grid_size: str):
    est = SVC(kernel="rbf", probability=False, random_state=RANDOM_STATE)
    if grid_size == "small":
        grid = {
            "clf__C": [0.1, 1.0, 10.0],
            "clf__gamma": ["scale", 0.01, 0.001],
        }
    else:
        grid = {
            "clf__C": [0.01, 0.1, 1.0, 10.0, 100.0],
            "clf__gamma": ["scale", 0.1, 0.01, 0.001, 0.0001],
        }
    return est, grid


def _rf(grid_size: str):
    est = RandomForestClassifier(
        random_state=RANDOM_STATE, n_jobs=1,
    )
    if grid_size == "small":
        grid = {
            "clf__n_estimators": [200, 400],
            "clf__max_depth": [None, 5],
            "clf__max_features": ["sqrt"],
        }
    else:
        grid = {
            "clf__n_estimators": [200, 400],
            "clf__max_depth": [None, 5, 10],
            "clf__max_features": ["sqrt", "log2"],
        }
    return est, grid


def _xgb(grid_size: str):
    est = XGBClassifier(
        tree_method="hist",
        n_jobs=1,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        verbosity=0,
    )
    if grid_size == "small":
        grid = {
            "clf__max_depth": [3, 5],
            "clf__eta": [0.1, 0.3],
            "clf__n_estimators": [200, 400],
        }
    else:
        grid = {
            "clf__max_depth": [3, 5, 7],
            "clf__eta": [0.1, 0.3],
            "clf__n_estimators": [200, 400],
        }
    return est, grid


MODEL_BUILDERS = {
    "logreg": _logreg,
    "linsvm": _linsvm,
    "rbfsvm": _rbfsvm,
    "rf": _rf,
    "xgb": _xgb,
}
MODELS = list(MODEL_BUILDERS.keys())
# Models whose AUC must come from decision_function (no predict_proba).
_DECISION_FN_MODELS = {"linsvm", "rbfsvm"}


# ---------------------------------------------------------------------------
@dataclass
class Knobs:
    """Ablation knobs (see the ablation specification (a-d))."""
    grid_size: str = "small"          # {"small","large"}  -- ablation (a)
    prescreen_k: int | None = None    # SelectKBest k, or None  -- ablation (b)
    inner_folds: int = 5              # {3,5}  -- ablation (c)
    calibration: bool = False         # also compute Brier + ECE  -- ablation (d)
    n_grid_configs_cap: int = 60      # safety cap on grid cardinality


# ---------------------------------------------------------------------------
def _build_pipeline(model: str, grid_size: str, prescreen_k: int | None, p: int):
    """Assemble a leakage-free Pipeline: [prescreen?] -> scaler -> clf.

    SelectKBest is placed BEFORE the scaler is irrelevant for f_classif ranking
    (rank-invariant to per-feature affine scaling), but we place scaler first so
    the classifier always sees standardized inputs; SelectKBest then keeps the
    top-k standardized features. Both steps are fit on training rows only.
    """
    est, grid = MODEL_BUILDERS[model](grid_size)
    steps = [("scaler", StandardScaler())]
    if prescreen_k is not None and prescreen_k < p:
        steps.append(("prescreen", SelectKBest(score_func=f_classif, k=prescreen_k)))
    steps.append(("clf", est))
    pipe = Pipeline(steps)
    return pipe, grid


def _grid_cardinality(grid: dict) -> int:
    n = 1
    for v in grid.values():
        n *= len(v)
    return n


def _make_search(pipe, grid, cv, knobs: Knobs, y_train=None):
    """HalvingGridSearchCV when the grid is large enough to benefit; else a plain
    GridSearchCV (halving needs >1 candidate and enough samples per rung).
    scoring='roc_auc'; refit=True so .best_estimator_ is available for NESTED.

    The halving first rung ('min_resources') is floored so that, after the
    cv split, every inner fold still contains BOTH classes. Without this, very
    imbalanced datasets (e.g. NSCLC-Radiogenomics: 16% minority) produce a
    single-class fold at the smallest rung and SVC.fit raises -> "All fits
    failed". The floor is derived from the minority-class count and inner k.
    """
    card = _grid_cardinality(grid)
    n_folds = getattr(cv, "n_splits", knobs.inner_folds)
    common = dict(scoring="roc_auc", n_jobs=1, error_score=0.5)
    if card <= 2:
        return GridSearchCV(pipe, grid, cv=cv, refit=True, **common)
    # Floor: enough rows that the minority class has >= n_folds members at the
    # first rung (so each stratified fold gets >=1 of each class), with margin.
    min_res = "exhaust"
    if y_train is not None:
        y_train = np.asarray(y_train)
        classes, counts = np.unique(y_train, return_counts=True)
        minority_frac = counts.min() / counts.sum()
        n_train = len(y_train)
        # need ceil( (n_folds+1) / minority_frac ) rows so minority survives folds
        floor = int(np.ceil((n_folds + 1) / max(minority_frac, 1e-9)))
        floor = min(max(floor, n_folds * len(classes) * 3), n_train)
        min_res = floor
    return HalvingGridSearchCV(
        pipe, grid, cv=cv, factor=3, refit=True, min_resources=min_res,
        random_state=RANDOM_STATE, **common,
    )


def _auc(estimator, X, y) -> float:
    """AUC via predict_proba if available, else decision_function (SVMs)."""
    if hasattr(estimator, "predict_proba"):
        s = estimator.predict_proba(X)[:, 1]
    else:
        s = estimator.decision_function(X)
    # Guard degenerate single-class test folds (cannot happen with stratified
    # folds on binary y of reasonable size, but keep deterministic).
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def _scores_for_metrics(estimator, X):
    """Probability-like scores in [0,1] for Brier/ECE. SVMs -> sigmoid of margin
    (monotone; adequate for calibration *gap* comparison, not absolute claims)."""
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(X)[:, 1]
    m = estimator.decision_function(X)
    return 1.0 / (1.0 + np.exp(-m))


def _ece(y_true, p, n_bins: int = 10) -> float:
    """Expected Calibration Error (equal-width bins)."""
    y_true = np.asarray(y_true)
    p = np.asarray(p)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.digitize(p, bins[1:-1], right=False)
    ece = 0.0
    n = len(p)
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        conf = p[m].mean()
        acc = y_true[m].mean()
        ece += (m.sum() / n) * abs(acc - conf)
    return float(ece)


def _full_metrics(estimator, X, y):
    """AUC, balanced accuracy, AUPRC, Brier, ECE for one fitted estimator/fold."""
    s = _scores_for_metrics(estimator, X)
    pred = (s >= 0.5).astype(int)
    out = {}
    if len(np.unique(y)) >= 2:
        out["auc"] = float(roc_auc_score(y, s))
        out["auprc"] = float(average_precision_score(y, s))
    else:
        out["auc"] = float("nan")
        out["auprc"] = float("nan")
    out["bacc"] = float(balanced_accuracy_score(y, pred))
    out["brier"] = float(brier_score_loss(y, s))
    out["ece"] = _ece(y, s)
    return out


# ---------------------------------------------------------------------------
def estimate_bias(
    X: np.ndarray,
    y: np.ndarray,
    outer_folds: list[tuple[np.ndarray, np.ndarray]],
    model: str,
    knobs: Knobs | None = None,
) -> dict[str, Any]:
    """Compute FLAT and NESTED estimates and their bias for one (dataset, model).

    Parameters
    ----------
    X, y : full dataset arrays.
    outer_folds : list of (train_idx, test_idx) from getCVSplits((X,y), ...).
        These canonical folds are used as BOTH the outer folds (NESTED) and the
        single CV used by the FLAT search -- identical fold geometry, so the two
        estimands differ only in honesty, not in fold luck.
    model : key in MODELS.
    knobs : ablation configuration.

    Returns dict with flat_auc, nested_auc, bias, timings, best configs, and (if
    knobs.calibration) flat/nested Brier + ECE.
    """
    if knobs is None:
        knobs = Knobs()
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).ravel().astype(int)
    n, p = X.shape
    inner_cv = StratifiedKFold(
        n_splits=knobs.inner_folds, shuffle=True, random_state=RANDOM_STATE
    )

    # ================= NESTED (honest) =================
    t0 = time.time()
    nested_test_aucs = []
    nested_cal = []  # per-fold full metrics on outer-test (for calibration axis)
    nested_best_configs = []
    for (tr, te) in outer_folds:
        Xtr, ytr = X[tr], y[tr]
        Xte, yte = X[te], y[te]
        pipe, grid = _build_pipeline(model, knobs.grid_size, knobs.prescreen_k, p)
        search = _make_search(pipe, grid, inner_cv, knobs, y_train=ytr)
        search.fit(Xtr, ytr)               # tuning sees outer-train ONLY
        best = search.best_estimator_       # already refit on all of outer-train
        nested_test_aucs.append(_auc(best, Xte, yte))
        nested_best_configs.append(search.best_params_)
        if knobs.calibration:
            nested_cal.append(_full_metrics(best, Xte, yte))
    nested_auc = float(np.nanmean(nested_test_aucs))
    nested_time = time.time() - t0

    # ================= FLAT (optimistic) =================
    # Single search over the WHOLE dataset using the SAME outer folds as CV.
    # The reported number is the best config's mean outer-CV AUC.
    t1 = time.time()
    pipe, grid = _build_pipeline(model, knobs.grid_size, knobs.prescreen_k, p)
    # Use the exact outer folds (list of (train,test)) as the cv iterable so the
    # FLAT CV geometry == NESTED outer geometry.
    flat_search = GridSearchCV(
        pipe, grid, cv=outer_folds, scoring="roc_auc",
        n_jobs=1, refit=False, error_score=0.5,
    )
    flat_search.fit(X, y)
    # best mean outer-CV AUC over configs == the optimistically reported score.
    flat_auc = float(np.max(flat_search.cv_results_["mean_test_score"]))
    best_idx = int(np.argmax(flat_search.cv_results_["mean_test_score"]))
    flat_best_config = flat_search.cv_results_["params"][best_idx]
    flat_time = time.time() - t1

    # Optional calibration axis for FLAT: refit the chosen flat config and read
    # its per-outer-fold Brier/ECE/AUPRC (held-out test rows of each outer fold).
    flat_cal = []
    if knobs.calibration:
        for (tr, te) in outer_folds:
            from sklearn.base import clone
            est = clone(pipe).set_params(**flat_best_config)
            est.fit(X[tr], y[tr])
            flat_cal.append(_full_metrics(est, X[te], y[te]))

    out = dict(
        model=model,
        n=n, p=p, pn_ratio=p / n,
        grid_size=knobs.grid_size,
        prescreen_k=knobs.prescreen_k,
        inner_folds=knobs.inner_folds,
        n_outer_folds=len(outer_folds),
        flat_auc=flat_auc,
        nested_auc=nested_auc,
        bias=flat_auc - nested_auc,
        flat_time_s=flat_time,
        nested_time_s=nested_time,
        cost_multiplier=(nested_time / flat_time) if flat_time > 0 else float("nan"),
        flat_best_config=str(flat_best_config),
        grid_cardinality=_grid_cardinality(grid),
    )
    if knobs.calibration and flat_cal and nested_cal:
        def agg(rows, key):
            return float(np.nanmean([r[key] for r in rows]))
        out.update(
            flat_brier=agg(flat_cal, "brier"),
            nested_brier=agg(nested_cal, "brier"),
            brier_gap=agg(flat_cal, "brier") - agg(nested_cal, "brier"),
            flat_ece=agg(flat_cal, "ece"),
            nested_ece=agg(nested_cal, "ece"),
            ece_gap=agg(flat_cal, "ece") - agg(nested_cal, "ece"),
            flat_auprc=agg(flat_cal, "auprc"),
            nested_auprc=agg(nested_cal, "auprc"),
            flat_bacc=agg(flat_cal, "bacc"),
            nested_bacc=agg(nested_cal, "bacc"),
        )
    return out
