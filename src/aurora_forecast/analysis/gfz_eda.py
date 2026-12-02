
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from aurora_forecast.analysis.storms import (
    kp_to_storm_level,
)
from aurora_forecast.processing.dataset import (
    load_gfz_dataset,
    aggregate_daily,
)


REPORT_DIR = Path("reports")
FIGURE_DIR = REPORT_DIR / "figures"

STORM_COLORS = [
    "#94a3b8",
    "#22c55e",
    "#eab308",
    "#f97316",
    "#ef4444",
    "#9333ea",
]


def generate_summary(
    df: pd.DataFrame,
    daily: pd.DataFrame,
) -> dict:

    category_counts = (
        daily["storm_level"]
        .value_counts()
        .reindex(range(6), fill_value=0)
    )

    storm_days = int(
        daily["storm_level"].ge(1).sum()
    )

    summary = {
        "total_observations": len(df),
        "total_days": len(daily),
        "start": df["interval_start"].min().isoformat(),
        "end": df["interval_end"].max().isoformat(),
        "minimum_kp": float(df["kp"].min()),
        "maximum_kp": float(df["kp"].max()),
        "mean_kp": float(df["kp"].mean()),
        "median_kp": float(df["kp"].median()),
        "standard_deviation": float(df["kp"].std()),
        "missing_values": int(
            df.isna().sum().sum()
        ),
        "storm_days": storm_days,
        "storm_day_percentage": round(
            storm_days / len(daily) * 100,
            3,
        ),
        "daily_storm_distribution": {
            f"G{level}": int(count)
            for level, count in category_counts.items()
        },
    }

    return summary


def save_figure(
    fig,
    filename: str,
) -> None:

    path = FIGURE_DIR / filename

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

    print(f"Saved figure: {path}")


def plot_kp_distribution(
    df: pd.DataFrame,
) -> None:

    counts = df["kp"].value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.bar(
        counts.index,
        counts.values,
        width=0.25,
        color="#2563eb",
    )

    ax.set_title(
        "Distribution of Three-Hourly Kp Observations"
    )

    ax.set_xlabel("Kp index")
    ax.set_ylabel("Number of observations")
    ax.set_xticks(range(10))

    save_figure(
        fig,
        "01_kp_distribution.png",
    )


def plot_daily_max_distribution(
    daily: pd.DataFrame,
) -> None:

    counts = (
        daily["kp_max"]
        .value_counts()
        .sort_index()
    )

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.bar(
        counts.index,
        counts.values,
        width=0.25,
        color="#0d9488",
    )

    ax.set_title("Distribution of Daily Maximum Kp")
    ax.set_xlabel("Daily maximum Kp")
    ax.set_ylabel("Number of days")
    ax.set_xticks(range(10))

    save_figure(
        fig,
        "02_daily_max_distribution.png",
    )


def plot_annual_activity(
    daily: pd.DataFrame,
) -> pd.DataFrame:

    annual = (
        daily.assign(
            year=daily["date"].dt.year
        )
        .groupby("year")
        .agg(
            mean_daily_kp=("kp_mean", "mean"),
            mean_daily_max=("kp_max", "mean"),
            maximum_kp=("kp_max", "max"),
            total_days=("kp_max", "count"),
            storm_days=(
                "storm_level",
                lambda x: x.ge(1).sum(),
            ),
        )
    )

    annual["storm_day_percentage"] = (
        annual["storm_days"]
        / annual["total_days"]
        * 100
    )

    fig, ax = plt.subplots(figsize=(13, 5))

    ax.plot(
        annual.index,
        annual["mean_daily_kp"],
        marker="o",
        label="Mean daily Kp",
    )

    ax.plot(
        annual.index,
        annual["mean_daily_max"],
        marker="s",
        label="Mean daily maximum Kp",
    )

    ax.set_title("Annual Geomagnetic Activity")
    ax.set_xlabel("Year")
    ax.set_ylabel("Kp index")
    ax.set_xticks(annual.index)
    ax.tick_params(axis="x", rotation=45)
    ax.legend()

    save_figure(
        fig,
        "03_annual_activity.png",
    )

    return annual


def plot_storm_distribution(
    daily: pd.DataFrame,
) -> None:

    counts = (
        daily["storm_level"]
        .value_counts()
        .reindex(range(6), fill_value=0)
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    bars = ax.bar(
        [f"G{i}" for i in range(6)],
        counts.values,
        color=STORM_COLORS,
    )

    ax.bar_label(bars)

    ax.set_title("Daily Geomagnetic Storm Distribution")
    ax.set_xlabel("Storm category")
    ax.set_ylabel("Number of days")

    save_figure(
        fig,
        "04_storm_distribution.png",
    )


def plot_annual_storm_days(
    annual: pd.DataFrame,
) -> None:

    fig, ax = plt.subplots(figsize=(13, 5))

    ax.bar(
        annual.index,
        annual["storm_days"],
        color="#d97706",
    )

    ax.set_title("Number of Storm Days per Year")
    ax.set_xlabel("Year")
    ax.set_ylabel("Storm days")
    ax.set_xticks(annual.index)
    ax.tick_params(axis="x", rotation=45)

    save_figure(
        fig,
        "05_annual_storm_days.png",
    )


def analyze_autocorrelation(
    daily: pd.DataFrame,
) -> pd.DataFrame:

    series = daily["kp_max"]

    lags = range(1, 61)

    correlations = pd.DataFrame({
        "lag_days": list(lags),
        "correlation": [
            series.autocorr(lag=lag)
            for lag in lags
        ],
    })

    fig, ax = plt.subplots(figsize=(13, 5))

    ax.bar(
        correlations["lag_days"],
        correlations["correlation"],
        color="#2563eb",
    )

    for lag, color in [
        (1, "#16a34a"),
        (2, "#ea580c"),
        (27, "#9333ea"),
    ]:
        ax.axvline(
            lag,
            color=color,
            linestyle="--",
            label=f"{lag}-day lag",
        )

    ax.axhline(0, color="black", linewidth=0.8)

    ax.set_title(
        "Autocorrelation of Daily Maximum Kp"
    )

    ax.set_xlabel("Lag in days")
    ax.set_ylabel("Pearson correlation")
    ax.legend()

    save_figure(
        fig,
        "06_autocorrelation.png",
    )

    return correlations


def plot_monthly_heatmap(
    daily: pd.DataFrame,
) -> None:

    monthly = daily.assign(
        year=daily["date"].dt.year,
        month=daily["date"].dt.month,
        storm_day=daily["storm_level"].ge(1),
    )

    heatmap = monthly.pivot_table(
        index="year",
        columns="month",
        values="storm_day",
        aggfunc="sum",
    )

    fig, ax = plt.subplots(figsize=(13, 9))

    sns.heatmap(
        heatmap,
        annot=True,
        fmt=".0f",
        cmap="YlOrRd",
        ax=ax,
    )

    ax.set_title(
        "Monthly Geomagnetic Storm Days"
    )

    ax.set_xlabel("Month")
    ax.set_ylabel("Year")

    save_figure(
        fig,
        "07_monthly_storm_heatmap.png",
    )


def plot_daily_timeline(
    daily: pd.DataFrame,
) -> None:

    fig, ax = plt.subplots(figsize=(16, 5))

    ax.plot(
        daily["date"],
        daily["kp_max"],
        linewidth=0.4,
        alpha=0.55,
        label="Daily maximum Kp",
    )

    rolling_mean = (
        daily["kp_max"]
        .rolling(window=27)
        .mean()
    )

    ax.plot(
        daily["date"],
        rolling_mean,
        linewidth=1.2,
        color="#dc2626",
        label="27-day trailing average",
    )

    ax.set_title(
        "Historical Geomagnetic Activity (2010–2025)"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Kp index")
    ax.set_ylim(0, 9.5)
    ax.legend()

    save_figure(
        fig,
        "08_historical_timeline.png",
    )


def run_analysis() -> None:

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    sns.set_theme(style="whitegrid")

    df = load_gfz_dataset()

    daily = aggregate_daily(df)

    daily["storm_level"] = (
        daily["kp_max"]
        .map(kp_to_storm_level)
    )

    daily["storm_category"] = (
        "G" + daily["storm_level"].astype(str)
    )

    summary = generate_summary(df, daily)

    print("\n--- Dataset Summary ---")

    print(json.dumps(summary, indent=4))

    with (
        REPORT_DIR / "gfz_summary.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(summary, file, indent=4)

    plot_kp_distribution(df)

    plot_daily_max_distribution(daily)

    annual = plot_annual_activity(daily)

    plot_storm_distribution(daily)

    plot_annual_storm_days(annual)

    correlations = analyze_autocorrelation(daily)

    plot_monthly_heatmap(daily)

    plot_daily_timeline(daily)

    extreme_days = (
        daily.nlargest(20, "kp_max")
        [
            [
                "date",
                "kp_max",
                "kp_mean",
                "storm_category",
            ]
        ]
    )

    daily.to_parquet(
        REPORT_DIR / "gfz_daily.parquet",
        index=False,
    )

    annual.to_csv(
        REPORT_DIR / "gfz_annual_summary.csv"
    )

    correlations.to_csv(
        REPORT_DIR / "gfz_autocorrelation.csv",
        index=False,
    )

    extreme_days.to_csv(
        REPORT_DIR / "gfz_extreme_days.csv",
        index=False,
    )

    print("\n--- Annual Activity ---")
    print(annual.round(3).to_string())

    print("\n--- Extreme Geomagnetic Days ---")
    print(extreme_days.to_string(index=False))

    print("\n--- Selected Autocorrelations ---")

    print(
        correlations[
            correlations["lag_days"].isin(
                [1, 2, 3, 7, 14, 27, 54]
            )
        ].to_string(index=False)
    )

    print("\nAnalysis completed successfully.")


if __name__ == "__main__":
    run_analysis()
