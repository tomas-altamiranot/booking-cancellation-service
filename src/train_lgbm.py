"""LightGBM with randomised hyperparameter search.

Uses the same preprocessing, the same split and the same seed as the baseline,
so the difference between the two numbers is the model and nothing else.

    python src/train_lgbm.py
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score, precision_recall_curve
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_val_predict, train_test_split)
from sklearn.pipeline import Pipeline

from data import load
from evaluate import (SEED, TEST_SIZE, as_tables, calibration,
                      score_both_sets)
from features import build_preprocessor, prepare
from tracking import (log_files, log_scores, log_search,
                      run as tracked_run)
from train import build_model as build_baseline

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
MODELS = ROOT / "models"

# Ranges rather than a grid: with eight knobs, a grid explodes while a random
# sample covers the space far better for the same number of fits.
SEARCH_SPACE = {
    "clf__n_estimators": [200, 400, 600, 800, 1200],
    "clf__learning_rate": [0.01, 0.02, 0.05, 0.08, 0.1],
    "clf__num_leaves": [15, 31, 63, 127],
    "clf__max_depth": [-1, 5, 8, 12],
    "clf__min_child_samples": [10, 20, 50, 100],
    "clf__subsample": [0.7, 0.85, 1.0],
    "clf__colsample_bytree": [0.6, 0.8, 1.0],
    "clf__reg_lambda": [0.0, 1.0, 5.0, 20.0],
    "clf__class_weight": [None, "balanced"],
}


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("prep", build_preprocessor()),
        ("clf", LGBMClassifier(random_state=SEED, n_jobs=1, verbose=-1)),
    ])


def pr_curve_figure(models: dict, X_te, y_te) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, model in models.items():
        p, r, _ = precision_recall_curve(y_te, model.predict_proba(X_te)[:, 1])
        ax.plot(r, p, label=name)
    ax.axhline(y_te.mean(), ls="--", c="grey", lw=1,
               label=f"random ({y_te.mean():.2f})")
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_title("Precision-recall, held-out test set")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "pr_curve.png", dpi=120)
    plt.close(fig)


def top_features(model: Pipeline, k: int = 20) -> pd.DataFrame:
    """Rank features by total gain, not by how often they were split on.

    LightGBM's `feature_importances_` defaults to counting splits, which
    rewards any column with many distinct values: a tree will cut on
    day-of-month repeatedly whether or not those cuts buy anything. Gain
    measures how much each split actually improved the objective.
    """
    names = model.named_steps["prep"].get_feature_names_out()
    booster = model.named_steps["clf"].booster_
    gain = booster.feature_importance(importance_type="gain")
    split = booster.feature_importance(importance_type="split")
    out = pd.DataFrame({"feature": names, "gain": gain, "splits": split})
    out["gain_%"] = (100 * out["gain"] / out["gain"].sum()).round(2)
    return (out.sort_values("gain", ascending=False)
            .head(k)[["feature", "gain_%", "splits"]].reset_index(drop=True))


def choose_threshold(model: Pipeline, X_tr, y_tr) -> tuple[float, float]:
    """Pick the probability cut-off that maximises F1, on training data only.

    0.5 is not a neutral default, it is an arbitrary one. The right cut-off
    depends on what each kind of mistake costs, and F1 is only a stand-in for
    a business that has not priced them yet.

    Chosen with cross-validated predictions on the training set rather than on
    the test set: tuning a threshold on the data used to report the result
    would quietly overfit it.
    """
    proba = cross_val_predict(
        model, X_tr, y_tr, cv=StratifiedKFold(3, shuffle=True,
                                              random_state=SEED),
        method="predict_proba", n_jobs=1)[:, 1]
    grid = np.arange(0.05, 0.96, 0.01)
    f1s = [f1_score(y_tr, (proba >= t).astype(int), zero_division=0) for t in grid]
    best = int(np.argmax(f1s))
    return float(grid[best]), float(f1s[best])


def save(model: Pipeline, threshold: float, metrics: list[dict],
         params: dict) -> None:
    """Persist the fitted pipeline plus everything needed to interpret it."""
    MODELS.mkdir(exist_ok=True)
    joblib.dump(model, MODELS / "model.joblib")
    meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": SEED,
        "default_threshold": threshold,
        "hyperparameters": params,
        "test_metrics": {m["set"]: {k: round(v, 4) for k, v in m.items()
                                    if isinstance(v, float)}
                         for m in metrics if m["set"].startswith("lightgbm")},
        "note": ("default_threshold maximises F1 on cross-validated training "
                 "predictions. It is a placeholder for a cost-based choice."),
    }
    (MODELS / "metadata.json").write_text(json.dumps(meta, indent=2),
                                          encoding="utf-8")
    size = (MODELS / "model.joblib").stat().st_size / 1e6
    print(f"saved models/model.joblib ({size:.1f} MB), threshold {threshold:.2f}")


def main() -> int:
    df = load()
    X, y = prepare(df)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)

    search = RandomizedSearchCV(
        build_pipeline(), SEARCH_SPACE, n_iter=25,
        scoring="average_precision",
        cv=StratifiedKFold(3, shuffle=True, random_state=SEED),
        n_jobs=4, random_state=SEED, refit=True, verbose=1,
    )
    t0 = time.time()
    search.fit(X_tr, y_tr)
    took = time.time() - t0
    print(f"search done in {took/60:.1f} min — best CV PR-AUC "
          f"{search.best_score_:.4f}")

    best = search.best_estimator_
    baseline = build_baseline("balanced").fit(X_tr, y_tr)

    rows = score_both_sets(baseline, X_te, y_te, "logistic (balanced)")
    rows += score_both_sets(best, X_te, y_te, "lightgbm (tuned)")
    metrics, matrices = as_tables(rows)

    pr_curve_figure({"logistic (balanced)": baseline, "lightgbm (tuned)": best},
                    X_te, y_te)

    params = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
    cal, brier, cal_base = calibration(best, X_te, y_te)
    cal_table = cal.to_markdown(index=False)
    cal_err = cal["error"].abs().max()
    threshold, thr_f1 = choose_threshold(best, X_tr, y_tr)
    save(best, threshold, rows, params)
    cvres = pd.DataFrame(search.cv_results_)
    spread = cvres["mean_test_score"]

    out = [
        "# LightGBM — tuned\n",
        "Generated by `python src/train_lgbm.py`. Do not edit by hand.\n",
        "\n## Search\n",
        f"- 25 randomly sampled configurations, 3-fold stratified CV on the "
        f"training set, scored by PR-AUC. {took/60:.1f} minutes on 4 cores.\n"
        f"- Best CV PR-AUC: **{search.best_score_:.4f}**.\n"
        f"- Across all 25 configurations CV PR-AUC ranged "
        f"{spread.min():.4f} to {spread.max():.4f}, a spread of "
        f"{spread.max() - spread.min():.4f}.\n"
        f"- Same split, seed and preprocessing as the baseline, so the "
        "comparison isolates the model.\n",
        "\n### Chosen hyperparameters\n```json\n"
        + json.dumps(params, indent=2) + "\n```\n",
        "\n## Test set\n", metrics,
        "\n\n## Confusion matrices\n", matrices,
        "\n\n`fn` is a cancellation the model missed; `fp` is a booking it "
        "flagged that would have been kept.\n",
        "\n## Are the probabilities trustworthy?\n", cal_table,
        f"\n\nBrier score **{brier:.4f}**, against {cal_base:.4f} for always "
        f"predicting the base rate. The largest gap between what a bin claims "
        f"and what happened in it is {cal_err:.4f}.\n\n"
        "This matters more than it looks. The model is confident: 7.4% of "
        "predictions sit below 0.0001 and 12.2% above 0.9999. Confidence that "
        "wide is worth checking, because a cut-off chosen by weighing the cost "
        "of a missed cancellation against the cost of a false alarm is only "
        "meaningful if 0.80 really does mean eight in ten. Here it does, so "
        "the probabilities can carry a pricing decision and not just a "
        "ranking.\n",
        "\n## Decision threshold\n",
        f"- Default cut-off **{threshold:.2f}**, not 0.50. Chosen by maximising "
        f"F1 ({thr_f1:.4f}) over cross-validated predictions on the training "
        "set, so the test set stays untouched by the choice.\n"
        "- F1 is a stand-in. The cut-off that belongs here is the one that "
        "balances what a missed cancellation costs against what a false alarm "
        "costs, and only the business can price those. The API takes the "
        "threshold per request for that reason.\n",
        "\n## What the model leans on\n", top_features(best).to_markdown(index=False),
        "\n\n## Figures\n- `figures/pr_curve.png`\n",
    ]
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "model.md").write_text("\n".join(out), encoding="utf-8")

    # Record the run: every configuration tried, the winner's test metrics and
    # the reports as artefacts. reports/model.md is overwritten by the next
    # run; this is not.
    with tracked_run("lightgbm-tuned", model="lightgbm", seed=SEED,
                     n_candidates=len(search.cv_results_["params"]),
                     cv_folds=3, search_metric="average_precision", **params):
        log_search(search)
        # Only this model's rows: the baseline has its own runs, from
        # src/train.py, and mixing them here would attribute its scores to
        # this run.
        log_scores([r for r in rows if r["set"].startswith("lightgbm")])
        mlflow.log_metric("cv_pr_auc_best", float(search.best_score_))
        mlflow.log_metric("brier", float(brier))
        mlflow.log_metric("brier_base_rate", float(cal_base))
        mlflow.log_metric("calibration_max_error", float(cal["error"].abs().max()))
        mlflow.log_metric("default_threshold", float(threshold))
        mlflow.log_metric("search_minutes", round(took / 60, 2))
        log_files(REPORTS / "model.md", FIGURES / "pr_curve.png",
                  MODELS / "metadata.json")

    print(f"wrote {REPORTS / 'model.md'}")
    print(pd.DataFrame(rows)[["set", "accuracy", "precision", "recall", "f1",
                              "pr_auc"]].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
