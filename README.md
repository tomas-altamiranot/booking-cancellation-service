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

## Data

`data/` is not tracked. Run `python src/data.py` to download the dataset.

Hotel booking demand dataset — Antonio, Almeida & Nunes (2019), *Data in Brief* 22,
distributed via [TidyTuesday](https://github.com/rfordatascience/tidytuesday/tree/master/data/2020/2020-02-11).

## Author

Tomás Altamirano — [github.com/tomas-altamiranot](https://github.com/tomas-altamiranot)
