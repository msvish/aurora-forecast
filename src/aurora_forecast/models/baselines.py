
from pathlib import Path

import numpy as np
import pandas as pd

from aurora_forecast.features.kp import (
    load_forecast_dataset,
)

from aurora_forecast.evaluation.metrics import (
    evaluate_forecast,
)


REPORT_DIR = Path("reports/baselines")


def split_dataset(
    df: pd.DataFrame,
) -> tuple:

    validation_start = pd.Timestamp(
        "2022-01-01",
        tz="UTC",
    )

    test_start = pd.Timestamp(
        "2024-01-01",
        tz="UTC",
    )

    # Ensure both target days are inside
    # the respective partition.
    train = df.loc[
        df["target_date_48h"] < validation_start
    ].copy()

    validation = df.loc[
        (df["issue_time"] >= validation_start)
        & (df["target_date_48h"] < test_start)
    ].copy()

    test = df.loc[
        df["issue_time"] >= test_start
    ].copy()

    return train, validation, test


def generate_predictions(
    train: pd.DataFrame,
    df: pd.DataFrame,
    horizon: str,
) -> dict:

    target = f"target_{horizon}"

    climatology = float(
        train[target].mean()
    )

    persistence = (
        df["kp_latest"].to_numpy()
    )

    recurrence = (
        df[f"kp_recurrence_{horizon}"]
        .to_numpy()
    )

    combined = (
        0.5 * persistence
        + 0.5 * recurrence
    )

    return {
        "climatology": np.full(
            len(df),
            climatology,
        ),
        "persistence": persistence,
        "recurrence_27d": recurrence,
        "combined": combined,
    }


def evaluate_partition(
    train: pd.DataFrame,
    df: pd.DataFrame,
    partition: str,
) -> tuple:

    results = []

    forecasts = []

    for horizon in ["24h", "48h"]:

        actual = df[
            f"target_{horizon}"
        ].to_numpy()

        predictions = generate_predictions(
            train,
            df,
            horizon,
        )

        for model, predicted in predictions.items():

            metrics = evaluate_forecast(
                actual,
                predicted,
            )

            results.append({
                "partition": partition,
                "model": model,
                "horizon": horizon,
                **metrics,
            })

            forecasts.append(
                pd.DataFrame({
                    "partition": partition,
                    "issue_time": df[
                        "issue_time"
                    ].to_numpy(),
                    "target_date": df[
                        f"target_date_{horizon}"
                    ].to_numpy(),
                    "model": model,
                    "horizon": horizon,
                    "actual_kp": actual,
                    "predicted_kp": predicted,
                })
            )

    return (
        pd.DataFrame(results),
        pd.concat(
            forecasts,
            ignore_index=True,
        ),
    )


def run_baselines() -> None:

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = load_forecast_dataset()

    train, validation, test = (
        split_dataset(df)
    )

    print("--- Dataset Split ---")
    print(f"Total samples: {len(df)}")
    print(f"Training: {len(train)}")
    print(f"Validation: {len(validation)}")
    print(f"Test: {len(test)}")

    validation_results, validation_forecasts = (
        evaluate_partition(
            train,
            validation,
            "validation",
        )
    )

    test_results, test_forecasts = (
        evaluate_partition(
            train,
            test,
            "test",
        )
    )

    results = pd.concat(
        [validation_results, test_results],
        ignore_index=True,
    )

    forecasts = pd.concat(
        [validation_forecasts, test_forecasts],
        ignore_index=True,
    )

    results.to_csv(
        REPORT_DIR / "metrics.csv",
        index=False,
    )

    forecasts.to_parquet(
        REPORT_DIR / "predictions.parquet",
        index=False,
    )

    columns = [
        "partition",
        "model",
        "horizon",
        "mae",
        "rmse",
        "precision",
        "recall",
        "tss",
    ]

    for partition in ["validation", "test"]:

        print(
            f"\n--- {partition.upper()} RESULTS ---"
        )

        selected = results.loc[
            results["partition"] == partition
        ]

        selected = selected.sort_values(
            ["horizon", "mae"]
        )

        print(
            selected[columns]
            .round(4)
            .to_string(index=False)
        )

    print(f"\nReports saved to: {REPORT_DIR}")


if __name__ == "__main__":
    run_baselines()
