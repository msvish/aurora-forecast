
import pandas as pd
import pytest

from aurora_forecast.features.kp import (
    build_forecast_dataset,
)

from aurora_forecast.evaluation.metrics import (
    evaluate_forecast,
)

from aurora_forecast.models.baselines import (
    split_dataset,
    generate_predictions,
)


@pytest.fixture
def daily_data():

    return pd.DataFrame({
        "date": pd.date_range(
            "2021-01-01",
            periods=1500,
            freq="1D",
            tz="UTC",
        ),
        "kp_max": [
            float(i % 10)
            for i in range(1500)
        ],
    })


def test_forecast_targets(daily_data):

    df = build_forecast_dataset(daily_data)

    row = df.iloc[0]

    source = daily_data.set_index("date")

    issue = row["issue_time"]

    assert row["target_24h"] == source.loc[
        issue, "kp_max"
    ]

    assert row["target_48h"] == source.loc[
        issue + pd.Timedelta(days=1),
        "kp_max",
    ]


def test_historical_feature(daily_data):

    df = build_forecast_dataset(daily_data)

    row = df.iloc[0]

    source = daily_data.set_index("date")

    historical_date = (
        row["issue_time"]
        - pd.Timedelta(days=2)
    )

    assert row["kp_latest"] == source.loc[
        historical_date,
        "kp_max",
    ]


def test_recurrence_alignment(daily_data):

    df = build_forecast_dataset(daily_data)

    row = df.iloc[0]

    source = daily_data.set_index("date")

    issue = row["issue_time"]

    assert row["kp_recurrence_24h"] == (
        source.loc[
            issue - pd.Timedelta(days=27),
            "kp_max",
        ]
    )

    assert row["kp_recurrence_48h"] == (
        source.loc[
            issue - pd.Timedelta(days=26),
            "kp_max",
        ]
    )


def test_split_has_no_target_overlap(daily_data):

    df = build_forecast_dataset(daily_data)

    train, validation, test = split_dataset(df)

    assert (
        train["target_date_48h"].max()
        < validation["issue_time"].min()
    )

    assert (
        validation["target_date_48h"].max()
        < test["issue_time"].min()
    )


def test_perfect_forecast():

    metrics = evaluate_forecast(
        [1.0, 5.0, 7.0],
        [1.0, 5.0, 7.0],
    )

    assert metrics["mae"] == 0.0
    assert metrics["rmse"] == 0.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["tss"] == 1.0


def test_no_storm_predictions():

    metrics = evaluate_forecast(
        [1.0, 5.0, 7.0],
        [1.0, 1.0, 1.0],
    )

    assert metrics["recall"] == 0.0
    assert metrics["false_negatives"] == 2
    assert metrics["tss"] == 0.0


def test_climatology_uses_training_data():

    train = pd.DataFrame({
        "target_24h": [1.0, 2.0, 3.0],
    })

    test = pd.DataFrame({
        "target_24h": [8.0, 9.0],
        "kp_latest": [3.0, 4.0],
        "kp_recurrence_24h": [2.0, 5.0],
    })

    predictions = generate_predictions(
        train,
        test,
        "24h",
    )

    assert predictions["climatology"].tolist() == [
        2.0,
        2.0,
    ]


def test_incomplete_daily_coverage(daily_data):

    incomplete = daily_data.drop(index=100)

    with pytest.raises(ValueError):
        build_forecast_dataset(incomplete)
