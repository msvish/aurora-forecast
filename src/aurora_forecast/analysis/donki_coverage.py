
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROCESSED_DIR = Path("data/processed/donki")
REPORT_DIR = Path("reports/donki")


def run_coverage_analysis():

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

    cmes["year"] = cmes["start_time"].dt.year

    flares["year"] = flares["begin_time"].dt.year

    cme_year_lookup = (
        cmes.groupby("cme_id")["year"].first()
    )

    analyses["year"] = analyses["cme_id"].map(
        cme_year_lookup
    )

    years = pd.Index(
        range(2010, 2026),
        name="year",
    )

    summary = pd.DataFrame(index=years)

    summary["cme_events"] = (
        cmes.groupby("year")["cme_id"].nunique()
    )

    summary["cme_analyses"] = (
        analyses.groupby("year")["analysis_id"].nunique()
    )

    summary["solar_flares"] = (
        flares.groupby("year")["flare_id"].nunique()
    )

    summary = summary.fillna(0).astype(int)

    print("\n--- Annual DONKI Coverage ---")

    print(summary.to_string())

    print("\n--- Missing Submission Timestamps ---")

    for name, df in [
        ("CMEs", cmes),
        ("Analyses", analyses),
        ("Flares", flares),
    ]:

        missing = df["submission_time"].isna()

        print(
            f"{name}: {missing.sum()}/{len(df)} "
            f"({missing.mean() * 100:.2f}%)"
        )

    print("\n--- Missing CME Measurements ---")

    columns = [
        "speed_km_s",
        "latitude_deg",
        "longitude_deg",
        "half_angle_deg",
    ]

    print(
        (
            analyses[columns].isna().mean() * 100
        ).round(2).to_string()
    )

    print("\n--- Annual Missing Longitude (%) ---")

    print(
        analyses.groupby("year")["longitude_deg"]
        .apply(lambda values: values.isna().mean() * 100)
        .round(2)
        .to_string()
    )

    print(
        "\nAnalyses without matching CME:",
        analyses["year"].isna().sum(),
    )

    for name, df, time_column in [
        ("cme", cmes, "start_time"),
        ("flare", flares, "begin_time"),
    ]:

        delay = (
            df["submission_time"] - df[time_column]
        ).dt.total_seconds() / 3600

        print(f"\n--- {name} Submission Delay (hours) ---")

        print(
            delay.describe(
                percentiles=[0.5, 0.9, 0.95, 0.99]
            ).round(2).to_string()
        )

    summary.to_csv(
        REPORT_DIR / "annual_coverage.csv"
    )

    for column in summary.columns:

        fig, ax = plt.subplots(
            figsize=(12, 5)
        )

        ax.bar(
            summary.index,
            summary[column],
        )

        ax.set_title(
            f"Annual DONKI {column.replace('_', ' ').title()}"
        )

        ax.set_xlabel("Year")
        ax.set_ylabel("Recorded events or analyses")
        ax.set_xticks(summary.index)

        ax.tick_params(
            axis="x",
            rotation=45,
        )

        ax.grid(
            axis="y",
            alpha=0.3,
        )

        fig.tight_layout()

        fig.savefig(
            REPORT_DIR / f"annual_{column}.png",
            dpi=150,
        )

        plt.close(fig)

    print(
        f"\nCoverage reports saved to: {REPORT_DIR}"
    )


if __name__ == "__main__":
    run_coverage_analysis()
