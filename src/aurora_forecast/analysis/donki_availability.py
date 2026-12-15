from pathlib import Path

import pandas as pd


PROCESSED_DIR = Path("data/processed/donki")
REPORT_DIR = Path("reports/donki")

AVAILABILITY_WINDOWS = [
    6,
    12,
    24,
    48,
    72,
    168,
    720,
]


def analyze_availability(
    df: pd.DataFrame,
    event_time_column: str,
    name: str,
) -> pd.DataFrame:

    df = df.copy()

    df[event_time_column] = pd.to_datetime(
        df[event_time_column],
        utc=True,
    )

    df["submission_time"] = pd.to_datetime(
        df["submission_time"],
        utc=True,
    )

    df["delay_hours"] = (
        df["submission_time"]
        - df[event_time_column]
    ).dt.total_seconds() / 3600

    df["year"] = df[event_time_column].dt.year

    valid = (
        df["delay_hours"].notna()
        & (df["delay_hours"] >= 0)
    )

    print(f"\n--- {name} Availability ---")

    print(f"Total records: {len(df)}")
    print(f"Valid delays: {valid.sum()}")
    print(f"Missing delays: {df['delay_hours'].isna().sum()}")
    print(f"Negative delays: {(df['delay_hours'] < 0).sum()}")

    for hours in AVAILABILITY_WINDOWS:

        available = (
            valid
            & (df["delay_hours"] <= hours)
        )

        percentage = (
            available.mean() * 100
            if len(df)
            else 0
        )

        print(
            f"Submitted within {hours:4} hours: "
            f"{available.sum():5}/{len(df)} "
            f"({percentage:.2f}%)"
        )

    annual_records = []

    for year, group in df.groupby("year"):

        delays = group["delay_hours"]

        valid_delays = (
            delays.notna()
            & (delays >= 0)
        )

        record = {
            "year": int(year),
            "total_records": len(group),
            "valid_delay_records": int(valid_delays.sum()),
            "median_delay_hours": (
                delays.loc[valid_delays].median()
            ),
        }

        for hours in AVAILABILITY_WINDOWS:

            available = (
                valid_delays
                & (delays <= hours)
            )

            record[f"available_{hours}h_count"] = (
                int(available.sum())
            )

            record[f"available_{hours}h_pct"] = (
                available.mean() * 100
            )

        annual_records.append(record)

    annual = pd.DataFrame(annual_records)

    print(f"\n--- Annual {name} Availability ---")

    columns = [
        "year",
        "total_records",
        "median_delay_hours",
        "available_24h_pct",
        "available_48h_pct",
        "available_72h_pct",
        "available_168h_pct",
    ]

    print(
        annual[columns]
        .round(2)
        .to_string(index=False)
    )

    annual.to_csv(
        REPORT_DIR / f"{name.lower()}_availability.csv",
        index=False,
    )

    delayed = df.loc[
        df["delay_hours"] > 720
    ].copy()

    delayed.to_parquet(
        REPORT_DIR / f"{name.lower()}_delayed_records.parquet",
        index=False,
    )

    return annual


def run_availability_analysis():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    cmes = pd.read_parquet(
        PROCESSED_DIR / "cme_events.parquet"
    )

    analyses = pd.read_parquet(
        PROCESSED_DIR / "cme_analyses.parquet"
    )

    flares = pd.read_parquet(
        PROCESSED_DIR / "solar_flares.parquet"
    )

    analyze_availability(
        cmes,
        event_time_column="start_time",
        name="CME",
    )

    analyze_availability(
        flares,
        event_time_column="begin_time",
        name="Flare",
    )

    # Associate CME analysis submission times
    # with their parent CME eruption times.
    #
    # Only use CME IDs with unambiguous start times.

    start_counts = (
        cmes.groupby("cme_id")["start_time"]
        .nunique()
    )

    unambiguous_ids = start_counts[
        start_counts == 1
    ].index

    parent_lookup = (
        cmes.loc[
            cmes["cme_id"].isin(unambiguous_ids),
            ["cme_id", "start_time"],
        ]
        .drop_duplicates("cme_id")
    )

    analyses = analyses.merge(
        parent_lookup,
        on="cme_id",
        how="left",
        validate="many_to_one",
    )

    print(
        "\nAnalyses without an unambiguous parent start time:",
        analyses["start_time"].isna().sum(),
    )

    analyze_availability(
        analyses,
        event_time_column="start_time",
        name="CME_Analysis",
    )

    print(
        f"\nAvailability reports saved to: {REPORT_DIR}"
    )


if __name__ == "__main__":
    run_availability_analysis()