"""Shared evaluation. Every model is scored by this code and no other.

If the baseline and the candidate each computed their own metrics, a
difference between them could be a difference in the measurement rather than
in the model.
"""
from __future__ import annotations

import pandas as pd
import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

SEED = 42
TEST_SIZE = 0.2


def scores(model, X, y, label: str) -> dict:
    """Metrics for one model on one set.

    Accuracy is reported because people ask for it, but it is the least useful
    number here: predicting "kept" for everything already scores 62.96%.
    """
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "set": label,
        "n": len(y),
        "accuracy": (tp + tn) / len(y),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, proba),
        "pr_auc": average_precision_score(y, proba),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def score_both_sets(model, X_te, y_te, name: str) -> list[dict]:
    """Score on the whole test set and on the No Deposit subset.

    The subset is where the business decision lives: the Non Refund segment is
    close to deterministic and flatters any model. See reports/eda.md.
    """
    rows = [scores(model, X_te, y_te, f"{name} / full")]
    mask = X_te["deposit_type"] == "No Deposit"
    rows.append(scores(model, X_te[mask], y_te[mask], f"{name} / No Deposit"))
    return rows


METRIC_COLS = ["set", "n", "accuracy", "precision", "recall", "f1",
               "roc_auc", "pr_auc"]
MATRIX_COLS = ["set", "tn", "fp", "fn", "tp"]


def as_tables(rows: list[dict]) -> tuple[str, str]:
    df = pd.DataFrame(rows)
    return (df[METRIC_COLS].round(4).to_markdown(index=False),
            df[MATRIX_COLS].to_markdown(index=False))


def calibration(model, X, y, n_bins: int = 10) -> tuple[pd.DataFrame, float, float]:
    """Do the predicted probabilities mean what they say?

    A model can rank well and still be wrong about magnitudes. Choosing a
    cut-off by comparing the cost of a missed cancellation against the cost of
    a false alarm only works if "0.80" really does mean eight in ten. This
    bins the predictions and compares each bin's claim against what actually
    happened.
    """
    proba = model.predict_proba(X)[:, 1]
    edges = np.append(np.linspace(0, 1, n_bins + 1)[:-1], 1.001)
    df = pd.DataFrame({"p": proba, "y": np.asarray(y)})
    df["bin"] = pd.cut(df["p"], edges, right=False)
    out = (df.groupby("bin", observed=True)
             .agg(bookings=("y", "size"), predicted=("p", "mean"),
                  observed=("y", "mean")))
    out["error"] = (out["observed"] - out["predicted"]).round(4)
    out = out.round(4).reset_index().astype({"bin": str})
    brier = brier_score_loss(y, proba)
    baseline = brier_score_loss(y, np.full(len(y), float(np.mean(y))))
    return out, brier, baseline
