import pandas as pd
import pytest

from aurora_forecast.processing.donki import (
    clean_cme_coordinates,
    normalize_cme_analysis,
    validate_cme_analyses,
)


@pytest.mark.parametrize("value", [999.0, -999.0])
def test_coordinate_placeholder(value, tmp_path):

    analysis = normalize_cme_analysis({
        "associatedCMEID": "CME-001",
        "latitude": value,
        "longitude": value,
        "speed": 1500,
        "halfAngle": 45,
    })

    df = clean_cme_coordinates(
        pd.DataFrame([analysis]),
        report_dir=tmp_path,
    )

    assert pd.isna(df.iloc[0]["latitude_deg"])
    assert pd.isna(df.iloc[0]["longitude_deg"])

    assert df.iloc[0]["latitude_deg_placeholder"] == 1
    assert df.iloc[0]["longitude_deg_placeholder"] == 1

    assert df.iloc[0]["speed_km_s"] == 1500
    assert df.iloc[0]["half_angle_deg"] == 45

    validate_cme_analyses(df)


def test_valid_coordinates_preserved(tmp_path):

    analysis = normalize_cme_analysis({
        "associatedCMEID": "CME-001",
        "latitude": -45,
        "longitude": 120,
        "speed": 999,
        "halfAngle": 30,
    })

    df = clean_cme_coordinates(
        pd.DataFrame([analysis]),
        report_dir=tmp_path,
    )

    assert df.iloc[0]["latitude_deg"] == -45
    assert df.iloc[0]["longitude_deg"] == 120
    assert df.iloc[0]["speed_km_s"] == 999

    assert df.iloc[0]["latitude_deg_placeholder"] == 0
    assert df.iloc[0]["longitude_deg_placeholder"] == 0

    validate_cme_analyses(df)


def test_unexpected_invalid_latitude(tmp_path):

    analysis = normalize_cme_analysis({
        "associatedCMEID": "CME-001",
        "latitude": 120,
        "speed": 1000,
    })

    df = clean_cme_coordinates(
        pd.DataFrame([analysis]),
        report_dir=tmp_path,
    )

    with pytest.raises(ValueError):
        validate_cme_analyses(df)


def test_existing_missing_coordinate(tmp_path):

    analysis = normalize_cme_analysis({
        "associatedCMEID": "CME-001",
        "latitude": None,
        "longitude": None,
        "speed": 1000,
    })

    df = clean_cme_coordinates(
        pd.DataFrame([analysis]),
        report_dir=tmp_path,
    )

    assert pd.isna(df.iloc[0]["latitude_deg"])
    assert pd.isna(df.iloc[0]["longitude_deg"])

    assert df.iloc[0]["latitude_deg_placeholder"] == 0
    assert df.iloc[0]["longitude_deg_placeholder"] == 0

    validate_cme_analyses(df)


def test_coordinate_audit_report(tmp_path):

    analysis = normalize_cme_analysis({
        "associatedCMEID": "CME-001",
        "latitude": 999,
        "longitude": -999,
        "speed": 1000,
    })

    clean_cme_coordinates(
        pd.DataFrame([analysis]),
        report_dir=tmp_path,
    )

    report = pd.read_csv(
        tmp_path / "cme_coordinate_corrections.csv"
    )

    assert len(report) == 2

    assert set(report["original_value"]) == {
        999.0,
        -999.0,
    }