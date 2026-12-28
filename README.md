# Booking Cancellation Service

Predicting which bookings get cancelled — and serving that prediction as an API.

## Why this project exists

I built and operate a booking system for **Hecho**, an art & coffee bar: customers
reserve a seat through a web form, pick a piece to paint, and the booking flows into a
CRM and the business calendar automatically.

Five months in, the numbers looked like this:

| | |
|---|---|
| Bookings processed | 98 |
| Guests served | 392 |
| **Cancellation rate** | **19.4%** |
| Estimated value of cancelled bookings | **~$1.5K** |

Nineteen cancellations. In a venue where each guest occupies a seat for two to three
hours, a cancellation that nobody saw coming is a seat that stays empty.

Ninety-eight bookings are nowhere near enough to train a model on. So this project uses
**119,390 hotel bookings** — the same problem shape, three orders of magnitude more
data — to learn which signals precede a cancellation, and wraps the result in the kind
of service I would actually deploy.

## What this is not

A notebook that reports 99% accuracy. The public dataset contains a column,
`reservation_status`, that is the answer in disguise:

| reservation_status | not cancelled | cancelled |
|---|---|---|
| Check-Out | 75,166 | 0 |
| Canceled | 0 | 43,017 |
| No-Show | 0 | 1,207 |

A model trained with that column in place is not predicting anything; it is reading the
label. It is dropped before any training happens, and the metrics here are lower and
real because of it.

## Status

Work in progress. See commit history.

## Stack

Python · pandas · scikit-learn · LightGBM · FastAPI · Docker · MLflow · pytest

## Running it

```bash
pip install -r requirements.txt
python src/data.py          # downloads the dataset
python src/eda.py           # regenerates reports/eda.md
python src/train.py         # logistic regression baseline
python src/train_lgbm.py    # tuned LightGBM, saves models/model.joblib
uvicorn api.main:app --reload
pytest
```

## The API

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Scores one booking. Takes an optional `threshold` query parameter. |
| `GET /health` | Whether a model is loaded. Reports `degraded` rather than failing when none is. |
| `GET /model-info` | Hyperparameters and held-out metrics of the model being served. |

The default cut-off is **0.44**, chosen by maximising F1 over cross-validated
predictions on the training set. 0.50 is an arbitrary default, not a neutral
one, and the right value depends on what a missed cancellation costs against
what a false alarm costs. That is a business decision, so the endpoint takes
the threshold per request.

The probabilities are calibrated well enough to carry such a decision:
binned against outcomes, the largest gap between what a bin claims and what
happened is 0.047, and the Brier score is 0.0775 against 0.2332 for
predicting the base rate. Details in `reports/model.md`.

## Tests

`pytest` — 18 tests. They do not check that the model is accurate; the
reports do that. They pin the invariants that would otherwise break quietly:

- The leaky columns never reach the model. This is the one that matters. A
  model trained on `reservation_status` scores near-perfectly and is
  worthless, and nothing crashes to tell you — the metrics just improve.
- Validation rejects impossible inputs with 422 instead of scoring them. A
  model will return a confident number for nonsense.
- The threshold is honoured rather than hard-coded, so the same booking can
  come back with opposite verdicts at 0.01 and 0.99.
- A country unseen in training degrades instead of raising.

Both leakage guards were checked by mutation: the guard was removed, the
suite was confirmed to fail, and the guard was restored. The first attempt at
one of these tests looped over the source module's own list of forbidden
columns, so deleting a name from that list also stopped the test from
checking it. It passed the mutation and caught nothing. It now names the
columns itself — a test has to state the invariant independently of the code
it guards.

## Experiment tracking

Every training run is recorded: parameters, metrics, the git commit behind
them, and the reports as artefacts.

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

The reports in `reports/` describe whichever run happened to be last, because
each run overwrites them. Tracking is what makes "was the previous setup
better?" answerable. All 25 configurations the search tried are recorded as
nested runs, not just the winner — the 24 that lost are the evidence that the
winner was worth choosing.

Runs go to SQLite rather than a directory of files: MLflow 3 deprecated the
file backend, and SQL is a better interface for the question "which settings
scored best" anyway.

```sql
SELECT r.name, ROUND(m.value, 4) AS cv_pr_auc
FROM runs r JOIN metrics m ON m.run_uuid = r.run_uuid
WHERE m.key = 'cv_pr_auc' ORDER BY m.value DESC LIMIT 5;
```

Metric names carry the full model label. A first version kept only the part
after the slash, so `logistic (balanced) / No Deposit` and
`lightgbm (tuned) / No Deposit` both wrote to `no_deposit__f1`, and two models
shared one metric while every chart still rendered.

MLflow telemetry is disabled in `src/tracking.py`. Nothing here contacts a
server.

## Docker

```bash
docker build -t booking-cancellation .
docker run -p 8000:8000 -v "$PWD/models:/app/models:ro" booking-cancellation
```

The model is mounted rather than baked in, so retraining does not require an
image rebuild and an 11 MB binary stays out of version control. The container
runs unprivileged.

**Not yet verified.** It was written where no Docker daemon was available, so
it has never been built. Treat the build as untested until it runs.

## Data

`data/` is not tracked. Run `python src/data.py` to download the dataset.

Hotel booking demand dataset — Antonio, Almeida & Nunes (2019), *Data in Brief* 22,
distributed via [TidyTuesday](https://github.com/rfordatascience/tidytuesday/tree/master/data/2020/2020-02-11).

## Author

Tomás Altamirano — [github.com/tomas-altamiranot](https://github.com/tomas-altamiranot)
