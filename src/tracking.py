"""Experiment tracking.

Reports in `reports/` describe the run that happened to be last. They are
overwritten every time a script runs, so the question "was the old
configuration better?" has no answer once you have moved on. Tracking keeps
every run instead: parameters, metrics and artefacts, each tied to the code
that produced it.

Runs go to a local SQLite file and artefacts to `mlruns/`, both gitignored.
Nothing here contacts a server. MLflow 3 deprecated the plain-directory
backend, and SQLite is queryable with ordinary SQL besides.

    mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
from __future__ import annotations

import subprocess
from contextlib import contextmanager
from pathlib import Path

import os

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

import mlflow  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
EXPERIMENT = "booking-cancellation"
TRACKING_URI = f"sqlite:///{ROOT / 'mlflow.db'}"
ARTIFACTS = (ROOT / "mlruns").as_uri()


def _git_sha() -> str:
    """Which commit produced this run.

    A tracked metric is only reproducible if you can get back to the code
    behind it, and "the working tree at the time" is not an address.
    """
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             cwd=ROOT, capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                               capture_output=True, text=True,
                               check=True).stdout.strip()
        return f"{sha}-dirty" if dirty else sha
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


@contextmanager
def run(name: str, **params):
    """Open a tracked run. A no-op if MLflow is not installed."""
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=ARTIFACTS)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=name) as active:
        mlflow.set_tag("git_sha", _git_sha())
        if params:
            mlflow.log_params(params)
        yield active


def log_scores(rows: list[dict]) -> None:
    """Flatten the evaluation rows into metric names that cannot collide.

    The whole label is slugified, not just its tail. An earlier version kept
    only the part after the slash, so "logistic (balanced) / No Deposit" and
    "lightgbm (tuned) / No Deposit" both became "no_deposit" and wrote two
    values to one metric. Two models silently sharing a metric name is worse
    than no tracking, because the chart still renders.
    """
    for row in rows:
        prefix = "".join(ch if ch.isalnum() else "_"
                         for ch in row["set"].lower()).strip("_")
        while "__" in prefix:
            prefix = prefix.replace("__", "_")
        for key, value in row.items():
            if isinstance(value, (int, float)) and key != "set":
                mlflow.log_metric(f"{prefix}__{key}", float(value))


def log_search(search) -> None:
    """Record every configuration the search tried, not just the winner.

    The 24 that lost are the evidence that the winner was worth choosing, and
    that the search space was wide enough to be worth searching.
    """
    results = search.cv_results_
    for i in range(len(results["params"])):
        with mlflow.start_run(run_name=f"candidate-{i:02d}", nested=True):
            mlflow.log_params({k.replace("clf__", ""): v
                               for k, v in results["params"][i].items()})
            mlflow.log_metric("cv_pr_auc", float(results["mean_test_score"][i]))
            mlflow.log_metric("cv_pr_auc_std", float(results["std_test_score"][i]))
            mlflow.log_metric("fit_seconds", float(results["mean_fit_time"][i]))
            mlflow.log_metric("rank", int(results["rank_test_score"][i]))


def log_files(*paths: Path) -> None:
    for path in paths:
        if path.exists():
            mlflow.log_artifact(str(path))
