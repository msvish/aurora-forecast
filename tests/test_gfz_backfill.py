
import pandas as pd
import pytest

from aurora_forecast.ingestion.backfill import (
    generate_monthly_batches,
    get_batch_filename,
    validate_batch_coverage,
)


def test_monthly_batch_count():

    batches = list(
        generate_monthly_batches(2024, 2024)
    )

    assert len(batches) == 12


def test_multiple_years():

    batches = list(
        generate_monthly_batches(2010, 2025)
    )

    assert len(batches) == 192


def test_leap_year():

    batches = list(
        generate_monthly_batches(2024, 2024)
    )

    assert batches[1] == (
        "2024-02-01T00:00:00Z",
        "2024-02-29T23:59:59Z",
    )


def test_non_leap_year():

    batches = list(
        generate_monthly_batches(2023, 2023)
    )

    assert batches[1][1] == (
        "2023-02-28T23:59:59Z"
    )


def test_invalid_year_range():

    with pytest.raises(ValueError):
        list(
            generate_monthly_batches(2025, 2020)
        )


def test_batch_filename():

    filename = get_batch_filename(
        "2024-01-01T00:00:00Z",
        "2024-01-31T23:59:59Z",
    )

    assert filename == "kp_2024-01-01_2024-01-31"


def test_complete_batch_coverage():

    df = pd.DataFrame({
        "interval_start": pd.date_range(
            "2024-01-01",
            periods=8,
            freq="3h",
            tz="UTC",
        )
    })

    validate_batch_coverage(
        df,
        "2024-01-01T00:00:00Z",
        "2024-01-01T23:59:59Z",
    )


def test_incomplete_batch_coverage():

    df = pd.DataFrame({
        "interval_start": pd.date_range(
            "2024-01-01",
            periods=7,
            freq="3h",
            tz="UTC",
        )
    })

    with pytest.raises(ValueError):

        validate_batch_coverage(
            df,
            "2024-01-01T00:00:00Z",
            "2024-01-01T23:59:59Z",
        )
