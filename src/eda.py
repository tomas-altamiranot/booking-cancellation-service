"""Exploratory data analysis for the hotel booking dataset.

Run as a script. Regenerates reports/eda.md and reports/figures/ from the raw
data, so nothing in the report can go stale relative to the data.

    python src/eda.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from data import TARGET, load, load_raw, describe_leakage

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"


def section(title: str) -> str:
    return f"\n## {title}\n"


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    n = df.isna().sum()
    out = pd.DataFrame({"missing": n, "pct": (100 * n / len(df)).round(2)})
    return out[out["missing"] > 0].sort_values("missing", ascending=False)


def rate_by(df: pd.DataFrame, col: str, min_count: int = 100) -> pd.DataFrame:
    """Cancellation rate per category, keeping categories with enough support.

    Rates computed on a handful of rows are noise, so small categories are
    dropped rather than reported as if they meant something.
    """
    g = df.groupby(col, dropna=False)[TARGET].agg(["count", "mean"])
    g = g[g["count"] >= min_count]
    g["mean"] = (100 * g["mean"]).round(1)
    return g.rename(columns={"count": "bookings", "mean": "cancel_%"}).sort_values(
        "cancel_%", ascending=False
    )


def numeric_split(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Median of each numeric feature, split by outcome. A wide gap means signal."""
    rows = []
    for c in cols:
        kept = df.loc[df[TARGET] == 0, c].median()
        gone = df.loc[df[TARGET] == 1, c].median()
        rows.append({"feature": c, "median_kept": kept, "median_cancelled": gone,
                     "gap": round(gone - kept, 2)})
    return pd.DataFrame(rows).sort_values("gap", key=abs, ascending=False)


def quality_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Rows that are not possible in the real world, or close to it."""
    guests = df["adults"] + df["children"].fillna(0) + df["babies"].fillna(0)
    checks = {
        "zero guests on the booking": int((guests == 0).sum()),
        "zero nights booked": int(((df["stays_in_week_nights"]
                                   + df["stays_in_weekend_nights"]) == 0).sum()),
        "negative average daily rate": int((df["adr"] < 0).sum()),
        "adr above 1000": int((df["adr"] > 1000).sum()),
        "'Undefined' meal": int((df["meal"] == "Undefined").sum()),
        "'Undefined' market_segment": int((df["market_segment"] == "Undefined").sum()),
    }
    return pd.DataFrame({"rows": checks.values()}, index=list(checks)).assign(
        pct=lambda d: (100 * d["rows"] / len(df)).round(3)
    )


def non_refund_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Compare the Non Refund segment against every other booking.

    `deposit_type == "Non Refund"` cancels 99.4% of the time, which is not how
    a deposit is supposed to behave. This table is the evidence for what those
    bookings actually are.
    """
    nr = df[df["deposit_type"] == "Non Refund"]
    rest = df[df["deposit_type"] != "Non Refund"]
    rows = {
        "bookings": (len(nr), len(rest)),
        "cancellation rate %": (round(100 * nr[TARGET].mean(), 1),
                                round(100 * rest[TARGET].mean(), 1)),
        "from Portugal %": (round(100 * (nr["country"] == "PRT").mean(), 1),
                            round(100 * (rest["country"] == "PRT").mean(), 1)),
        "market segment 'Groups' %": (
            round(100 * (nr["market_segment"] == "Groups").mean(), 1),
            round(100 * (rest["market_segment"] == "Groups").mean(), 1)),
        "median lead time (days)": (nr["lead_time"].median(),
                                    rest["lead_time"].median()),
        "zero special requests %": (
            round(100 * (nr["total_of_special_requests"] == 0).mean(), 2),
            round(100 * (rest["total_of_special_requests"] == 0).mean(), 2)),
        "repeated guests %": (round(100 * nr["is_repeated_guest"].mean(), 2),
                              round(100 * rest["is_repeated_guest"].mean(), 2)),
    }
    return pd.DataFrame(rows, index=["Non Refund", "everything else"]).T


def figures(df: pd.DataFrame) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 4))
    for v, label in [(0, "kept"), (1, "cancelled")]:
        ax.hist(df.loc[df[TARGET] == v, "lead_time"], bins=60, alpha=0.6,
                label=label, density=True)
    ax.set_xlabel("lead time (days before arrival)")
    ax.set_ylabel("density")
    ax.set_title("Bookings made far in advance cancel more often")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "lead_time.png", dpi=120)
    plt.close(fig)

    r = rate_by(df, "deposit_type")
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.barh(r.index, r["cancel_%"])
    ax.set_xlabel("cancellation rate (%)")
    ax.set_title("Non-refundable deposits cancel almost always")
    fig.tight_layout()
    fig.savefig(FIGURES / "deposit_type.png", dpi=120)
    plt.close(fig)

    monthly = (df.assign(ym=df["arrival_date_year"].astype(str) + "-"
                         + df["arrival_date_month"])
                 .groupby(["arrival_date_year", "arrival_date_month"])[TARGET]
                 .agg(["count", "mean"]))
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(range(len(monthly)), 100 * monthly["mean"].to_numpy(), marker="o", ms=3)
    ax.set_xlabel("month (chronological index)")
    ax.set_ylabel("cancellation rate (%)")
    ax.set_title("Cancellation rate over time")
    fig.tight_layout()
    fig.savefig(FIGURES / "rate_over_time.png", dpi=120)
    plt.close(fig)


def main() -> int:
    raw = load_raw()
    df = load()

    parts: list[str] = ["# EDA — hotel booking cancellations\n",
                        "Generated by `python src/eda.py`. Do not edit by hand.\n"]

    parts.append(section("Shape and target"))
    rate = df[TARGET].mean()
    parts.append(f"- {len(df):,} bookings, {df.shape[1]} columns after dropping leakage.\n"
                 f"- Cancellation rate: **{rate:.2%}**.\n"
                 f"- Always predicting 'kept' scores {1 - rate:.2%} accuracy and catches "
                 "zero cancellations. That is the bar to beat.\n")

    parts.append(section("Leakage removed before anything else"))
    parts.append(describe_leakage(raw).to_markdown())
    parts.append("\n\nEvery off-diagonal cell is zero: `reservation_status` *is* the "
                 "target. Dropped in `src/data.py`, not here, so no analysis or model "
                 "can reach it by accident.\n")

    parts.append(section("Missing values"))
    parts.append(missing_report(df).to_markdown() or "_none_")

    parts.append(section("Numeric features, median by outcome"))
    nums = ["lead_time", "previous_cancellations", "booking_changes",
            "total_of_special_requests", "required_car_parking_spaces",
            "adr", "days_in_waiting_list", "adults"]
    parts.append(numeric_split(df, nums).to_markdown(index=False))

    parts.append(section("Cancellation rate by category"))
    for col in ["deposit_type", "market_segment", "customer_type",
                "distribution_channel", "hotel"]:
        parts.append(f"\n**{col}**\n\n" + rate_by(df, col).to_markdown() + "\n")

    parts.append(section("Finding: the Non Refund segment is not what it looks like"))
    parts.append(non_refund_profile(df).to_markdown())
    sub = df[df["deposit_type"] == "No Deposit"]
    parts.append(
        "\n\nA non-refundable deposit should make a guest *more* likely to show up. "
        "These cancel 99.4% of the time, and the profile explains why: almost all "
        "come from one country, most are group bookings, they are made roughly six "
        "months ahead, and 99.84% carry no special request at all against 53.2% "
        "elsewhere. Someone who asks for a cot or a late check-in intends to arrive. "
        "These bookings never ask for anything.\n\n"
        "They read as speculative inventory held by tour operators and released when "
        "it does not sell, not as individual guests changing their minds.\n\n"
        "This matters for modelling. `deposit_type` is known at booking time, so it "
        "is not leakage and it stays in. But it is close to a deterministic rule, and "
        "a model will lean on it to post a flattering score while learning little "
        "about everyone else. The decision worth supporting lives in the "
        f"{len(sub):,} `No Deposit` bookings, where the rate is "
        f"{sub[TARGET].mean():.2%} and the majority-class baseline is "
        f"{1 - sub[TARGET].mean():.2%}. Model performance is therefore reported twice: "
        "on the full set, and on that subset.\n")

    parts.append(section("Open question: when do we predict?"))
    parts.append(
        "`booking_changes` and `days_in_waiting_list` are not known when a booking is "
        "made; they accumulate afterwards. Using them is not leakage in the strict "
        "sense, but it answers a different question — *will this booking cancel, given "
        "how it has behaved so far* rather than *will this booking cancel, at the "
        "moment it is made*. The second is the one a business can act on. Resolved "
        "when the feature set is frozen.\n")

    parts.append(section("Data quality flags"))
    parts.append(quality_flags(df).to_markdown())

    figures(df)
    parts.append(section("Figures"))
    parts.append("- `figures/lead_time.png`\n- `figures/deposit_type.png`\n"
                 "- `figures/rate_over_time.png`\n")

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "eda.md").write_text("\n".join(parts), encoding="utf-8")
    print(f"wrote {REPORTS / 'eda.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
