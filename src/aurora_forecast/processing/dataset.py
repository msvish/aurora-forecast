
from pathlib import Path

import pandas as pd

from aurora_forecast.processing.gfz import (
    validate_processed_data,
)


GFZ_DATA_DIR = Path("data/processed/gfz")


def load_gfz_dataset(
    directory: Path = GFZ_DATA_DIR,
    start_year: int = 2010,
    end_year: int = 2025,
) -> pd.DataFrame:

    if start_year > end_year:
        raise ValueError("Invalid year range")

    files = sorted(directory.glob("kp_*.parquet"))

    if not files:
        raise FileNotFoundError(
            f"No Parquet files found in {directory}"
        )

    frames = [
        pd.read_parquet(file)
        for file in files
    ]

    df = pd.concat(frames, ignore_index=True)

    start = pd.Timestamp(
        f"{start_year}-01-01",
        tz="UTC",
    )

    end = pd.Timestamp(
        f"{end_year + 1}-01-01",
        tz="UTC",
    )

    df = df.loc[
        (df["interval_start"] >= start)
        & (df["interval_start"] < end)
    ]

    df = df.sort_values(
        "interval_start"
    ).reset_index(drop=True)

    if df.empty:
        raise ValueError("Selected dataset is empty")

    validate_processed_data(df)

    expected_timestamps = pd.date_range(
        start=start,
        end=end,
        freq="3h",
        inclusive="left",
    )

    actual_timestamps = pd.DatetimeIndex(
        df["interval_start"]
    )

    if not actual_timestamps.equals(
        expected_timestamps
    ):
        raise ValueError(
            "Historical dataset coverage is incomplete"
        )

    return df


def aggregate_daily(
    df: pd.DataFrame,
) -> pd.DataFrame:

    daily = (
        df.set_index("interval_start")
        .resample("1D")
        .agg(
            kp_max=("kp", "max"),
            kp_mean=("kp", "mean"),
            kp_min=("kp", "min"),
            kp_std=("kp", "std"),
            observations=("kp", "count"),
        )
    )

    if not daily["observations"].eq(8).all():
        raise ValueError(
            "Incomplete daily observations detected"
        )

    daily.index.name = "date"

    return daily.reset_index()


if __name__ == "__main__":

    df = load_gfz_dataset()
    daily = aggregate_daily(df)

    print("--- Historical Dataset ---")
    print(f"Observations: {len(df)}")
    print(f"Start: {df['interval_start'].min()}")
    print(f"End: {df['interval_end'].max()}")
    print(f"Daily records: {len(daily)}")

    print("\nDaily observations:")
    print(daily.head().to_string(index=False))
