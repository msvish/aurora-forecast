
import pandas as pd

from aurora_forecast.processing.dataset import (
    load_gfz_dataset,
    aggregate_daily,
)


def build_forecast_dataset(
    daily: pd.DataFrame,
    observation_lag_days: int = 2,
) -> pd.DataFrame:

    if observation_lag_days < 1:
        raise ValueError(
            "Observation lag must be at least one day"
        )

    if observation_lag_days > 26:
        raise ValueError(
            "Observation lag exceeds recurrence window"
        )

    df = daily.copy()

    df = df.sort_values("date").reset_index(drop=True)

    dates = pd.DatetimeIndex(df["date"])

    expected = pd.date_range(
        start=dates.min(),
        end=dates.max(),
        freq="1D",
    )

    if not dates.equals(expected):
        raise ValueError("Daily coverage is incomplete")

    # Forecasts are issued at midnight UTC.
    df["issue_time"] = df["date"]

    df["target_date_24h"] = df["date"]

    df["target_date_48h"] = (
        df["date"] + pd.Timedelta(days=1)
    )

    # Targets: maximum Kp within each future window.
    df["target_24h"] = df["kp_max"]

    df["target_48h"] = df["kp_max"].shift(-1)

    # Historical observation available before issuance.
    df["kp_latest"] = df["kp_max"].shift(
        observation_lag_days
    )

    # Recurrence is relative to each target date.
    df["kp_recurrence_24h"] = (
        df["kp_max"].shift(27)
    )

    df["kp_recurrence_48h"] = (
        df["kp_max"].shift(26)
    )

    historical = df["kp_max"].shift(
        observation_lag_days
    )

    df["kp_rolling_mean_7"] = (
        historical.rolling(7).mean()
    )

    df["kp_rolling_mean_27"] = (
        historical.rolling(27).mean()
    )

    df["kp_rolling_std_7"] = (
        historical.rolling(7).std()
    )

    columns = [
        "issue_time",
        "target_date_24h",
        "target_date_48h",
        "kp_latest",
        "kp_recurrence_24h",
        "kp_recurrence_48h",
        "kp_rolling_mean_7",
        "kp_rolling_mean_27",
        "kp_rolling_std_7",
        "target_24h",
        "target_48h",
    ]

    return (
        df[columns]
        .dropna()
        .reset_index(drop=True)
    )


def load_forecast_dataset(
    observation_lag_days: int = 2,
) -> pd.DataFrame:

    observations = load_gfz_dataset()

    daily = aggregate_daily(observations)

    return build_forecast_dataset(
        daily,
        observation_lag_days,
    )


if __name__ == "__main__":

    df = load_forecast_dataset()

    print(f"Forecast samples: {len(df)}")

    print(
        df.head().to_string(index=False)
    )
