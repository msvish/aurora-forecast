
import pytest
import pandas as pd

from aurora_forecast.processing.gfz import (
    transform_data,
    validate_raw_data,
)


@pytest.fixture
def sample_data():
    return {
        "Kp": [0.667, 0.333, 2.0],
        "datetime": [
            "2024-01-01T00:00:00Z",
            "2024-01-01T03:00:00Z",
            "2024-01-01T06:00:00Z",
        ],
        "status": ["def", "def", "def"],
        "meta": {
            "source": "GFZ Potsdam",
            "license": "CC BY 4.0",
        },
    }


def test_valid_raw_data(sample_data):
    validate_raw_data(sample_data)


def test_missing_field(sample_data):
    del sample_data["Kp"]

    with pytest.raises(ValueError):
        validate_raw_data(sample_data)


def test_mismatched_array_lengths(sample_data):
    sample_data["Kp"].append(3.0)

    with pytest.raises(ValueError):
        validate_raw_data(sample_data)


def test_transform_data(sample_data):
    df = transform_data(sample_data)

    assert len(df) == 3

    assert df["kp"].iloc[0] == 0.667

    assert df["interval_end"].iloc[0] == pd.Timestamp(
        "2024-01-01T03:00:00Z"
    )


def test_invalid_kp(sample_data):
    sample_data["Kp"][0] = 10.0

    with pytest.raises(ValueError):
        transform_data(sample_data)


def test_duplicate_timestamp(sample_data):
    sample_data["datetime"][1] = sample_data["datetime"][0]

    with pytest.raises(ValueError):
        transform_data(sample_data)


def test_missing_interval(sample_data):
    sample_data["datetime"][2] = "2024-01-01T09:00:00Z"

    with pytest.raises(ValueError):
        transform_data(sample_data)


def test_non_definitive_status(sample_data):
    sample_data["status"][0] = "prov"

    with pytest.raises(ValueError):
        transform_data(sample_data)


def test_invalid_interval_boundary(sample_data):
    sample_data["datetime"][0] = "2024-01-01T01:00:00Z"

    with pytest.raises(ValueError):
        transform_data(sample_data)
