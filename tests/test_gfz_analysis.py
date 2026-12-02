
import pandas as pd
import pytest

from aurora_forecast.analysis.storms import (
    kp_to_storm_level,
    kp_to_storm_category,
)

from aurora_forecast.processing.dataset import (
    aggregate_daily,
)


@pytest.mark.parametrize(
    "kp, expected",
    [
        (0.0, 0),
        (4.333, 0),
        (4.667, 1),
        (5.0, 1),
        (5.333, 1),
        (6.0, 2),
        (7.0, 3),
        (8.0, 4),
        (8.667, 4),
        (9.0, 5),
    ],
)
def test_storm_levels(kp, expected):

    assert kp_to_storm_level(kp) == expected


@pytest.mark.parametrize(
    "kp",
    [-1.0, 10.0, float("nan"), float("inf")],
)
def test_invalid_kp(kp):

    with pytest.raises(ValueError):
        kp_to_storm_level(kp)


def test_storm_category():

    assert kp_to_storm_category(7.0) == "G3"


@pytest.fixture
def daily_sample():

    return pd.DataFrame({
        "interval_start": pd.date_range(
            "2024-01-01",
            periods=8,
            freq="3h",
            tz="UTC",
        ),
        "kp": [
            1.0,
            2.0,
            3.0,
            4.0,
            5.0,
            3.0,
            2.0,
            1.0,
        ],
    })


def test_daily_aggregation(daily_sample):

    daily = aggregate_daily(daily_sample)

    assert len(daily) == 1

    assert daily["kp_max"].iloc[0] == 5.0

    assert daily["kp_min"].iloc[0] == 1.0

    assert daily["kp_mean"].iloc[0] == 2.625

    assert daily["observations"].iloc[0] == 8


def test_incomplete_day(daily_sample):

    incomplete = daily_sample.iloc[:-1]

    with pytest.raises(ValueError):
        aggregate_daily(incomplete)
