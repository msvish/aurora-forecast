import math

import pandas as pd
import pytest

from aurora_forecast.processing.donki import (
    parse_timestamp,
    parse_number,
    flare_class_to_flux,
    normalize_cme_event,
    normalize_cme_analysis,
    normalize_flare,
    validate_cme_analyses,
    validate_cme_events,
    validate_flares,
    build_dataframe,
)


@pytest.mark.parametrize(
    "flare_class,expected",
    [
        ("A1.0", 1e-8),
        ("B2.0", 2e-7),
        ("C3.0", 3e-6),
        ("M5.2", 5.2e-5),
        ("X2.3", 2.3e-4),
    ],
)
def test_flare_flux(flare_class, expected):

    assert flare_class_to_flux(
        flare_class
    ) == pytest.approx(expected)


def test_invalid_flare_class():

    with pytest.raises(ValueError):
        flare_class_to_flux("Z4.0")


def test_missing_flare_class():

    assert flare_class_to_flux(None) is None


def test_timestamp_conversion():

    timestamp = parse_timestamp(
        "2024-05-08T12:00Z"
    )

    assert timestamp == pd.Timestamp(
        "2024-05-08T12:00:00Z"
    )


def test_missing_timestamp():

    assert pd.isna(
        parse_timestamp(None)
    )


def test_invalid_number():

    with pytest.raises(ValueError):
        parse_number(float("inf"))


def test_normalize_cme_event():

    event = {
        "activityID": "CME-001",
        "startTime": "2024-05-08T10:00Z",
        "submissionTime": "2024-05-08T12:00Z",
    }

    normalized = normalize_cme_event(event)

    assert normalized["cme_id"] == "CME-001"

    assert "record_id" in normalized


def test_missing_event_id():

    with pytest.raises(ValueError):
        normalize_cme_event({})


def test_normalize_cme_analysis():

    analysis = {
        "associatedCMEID": "CME-001",
        "speed": 1500,
        "latitude": -10,
        "longitude": 20,
        "halfAngle": 45,
    }

    normalized = normalize_cme_analysis(
        analysis
    )

    assert normalized["speed_km_s"] == 1500

    assert normalized["half_angle_deg"] == 45


def test_nested_cme_analysis():

    normalized = normalize_cme_analysis(
        {"speed": 1000},
        parent_cme_id="CME-001",
    )

    assert normalized["cme_id"] == "CME-001"


def test_conflicting_cme_ids():

    with pytest.raises(ValueError):

        normalize_cme_analysis(
            {"associatedCMEID": "CME-002"},
            parent_cme_id="CME-001",
        )


def test_normalize_flare():

    flare = {
        "flrID": "FLR-001",
        "beginTime": "2024-05-08T10:00Z",
        "peakTime": "2024-05-08T10:30Z",
        "classType": "X2.3",
    }

    normalized = normalize_flare(flare)

    assert normalized[
        "peak_flux_w_m2"
    ] == pytest.approx(2.3e-4)

    assert normalized[
        "log_peak_flux"
    ] == pytest.approx(
        math.log10(2.3e-4)
    )


def test_negative_cme_speed():

    analysis = normalize_cme_analysis({
        "associatedCMEID": "CME-001",
        "speed": -100,
    })

    with pytest.raises(ValueError):

        validate_cme_analyses(
            pd.DataFrame([analysis])
        )


def test_invalid_latitude():

    analysis = normalize_cme_analysis({
        "associatedCMEID": "CME-001",
        "speed": 1000,
        "latitude": 120,
    })

    with pytest.raises(ValueError):

        validate_cme_analyses(
            pd.DataFrame([analysis])
        )


def test_invalid_cme_timestamp():

    event = normalize_cme_event({
        "activityID": "CME-001",
        "startTime": "2024-05-08T10:00Z",
        "submissionTime": "2024-05-08T09:00Z",
    })

    with pytest.raises(ValueError):

        validate_cme_events(
            pd.DataFrame([event])
        )


def test_invalid_flare_timestamp():

    flare = normalize_flare({
        "flrID": "FLR-001",
        "beginTime": "2024-05-08T10:00Z",
        "peakTime": "2024-05-08T09:00Z",
        "classType": "M5.2",
    })

    with pytest.raises(ValueError):

        validate_flares(
            pd.DataFrame([flare])
        )


def test_duplicate_analysis():

    analysis = {
        "associatedCMEID": "CME-001",
        "speed": 1000,
    }

    first = normalize_cme_analysis(analysis)

    second = normalize_cme_analysis(analysis)

    df = build_dataframe(
        [first, second],
        columns=list(first.keys()),
    )

    assert len(df) == 1


def test_distinct_analysis_versions():

    first = normalize_cme_analysis({
        "associatedCMEID": "CME-001",
        "speed": 1000,
    })

    second = normalize_cme_analysis({
        "associatedCMEID": "CME-001",
        "speed": 1500,
    })

    df = build_dataframe(
        [first, second],
        columns=list(first.keys()),
    )

    assert len(df) == 2


from aurora_forecast.processing.donki import (
    quarantine_invalid_cme_events,
)


def test_quarantine_invalid_cme(tmp_path):

    valid = normalize_cme_event({
        "activityID": "CME-VALID",
        "startTime": "2024-05-08T10:00Z",
        "submissionTime": "2024-05-08T12:00Z",
    })

    invalid = normalize_cme_event({
        "activityID": "CME-INVALID",
        "startTime": "2024-05-08T10:00Z",
        "submissionTime": "2024-05-08T08:00Z",
    })

    cme_df = pd.DataFrame([valid, invalid])

    analysis_df = pd.DataFrame([
        normalize_cme_analysis({
            "associatedCMEID": "CME-VALID",
            "speed": 1000,
        }),
        normalize_cme_analysis({
            "associatedCMEID": "CME-INVALID",
            "speed": 1500,
        }),
    ])

    clean_events, clean_analyses = (
        quarantine_invalid_cme_events(
            cme_df,
            analysis_df,
            quarantine_dir=tmp_path,
        )
    )

    assert len(clean_events) == 1
    assert len(clean_analyses) == 1

    assert clean_events.iloc[0][
        "cme_id"
    ] == "CME-VALID"

    assert clean_analyses.iloc[0][
        "cme_id"
    ] == "CME-VALID"

    quarantined = pd.read_parquet(
        tmp_path / "invalid_cme_events.parquet"
    )

    assert len(quarantined) == 1

    assert quarantined.iloc[0][
        "cme_id"
    ] == "CME-INVALID"

    assert quarantined.iloc[0][
        "delay_hours"
    ] == pytest.approx(-2.0)

    validate_cme_events(clean_events)


def test_quarantine_all_valid(tmp_path):

    event = normalize_cme_event({
        "activityID": "CME-VALID",
        "startTime": "2024-05-08T10:00Z",
        "submissionTime": "2024-05-08T12:00Z",
    })

    analysis = normalize_cme_analysis({
        "associatedCMEID": "CME-VALID",
        "speed": 1000,
    })

    clean_events, clean_analyses = (
        quarantine_invalid_cme_events(
            pd.DataFrame([event]),
            pd.DataFrame([analysis]),
            quarantine_dir=tmp_path,
        )
    )

    assert len(clean_events) == 1
    assert len(clean_analyses) == 1

    assert pd.read_parquet(
        tmp_path / "invalid_cme_events.parquet"
    ).empty

    assert pd.read_parquet(
        tmp_path / "invalid_cme_analyses.parquet"
    ).empty


def test_quarantine_missing_submission(tmp_path):

    event = normalize_cme_event({
        "activityID": "CME-MISSING",
        "startTime": "2024-05-08T10:00Z",
        "submissionTime": None,
    })

    analysis = normalize_cme_analysis({
        "associatedCMEID": "CME-MISSING",
        "speed": 1000,
    })

    clean_events, clean_analyses = (
        quarantine_invalid_cme_events(
            pd.DataFrame([event]),
            pd.DataFrame([analysis]),
            quarantine_dir=tmp_path,
        )
    )

    assert len(clean_events) == 1
    assert len(clean_analyses) == 1

    assert pd.isna(
        clean_events.iloc[0]["submission_time"]
    )

from aurora_forecast.processing.donki import (
    quarantine_invalid_flares,
)


def make_flare(**overrides):

    record = {
        "flrID": "FLR-001",
        "beginTime": "2024-05-08T10:00Z",
        "peakTime": "2024-05-08T10:30Z",
        "endTime": "2024-05-08T11:00Z",
        "submissionTime": "2024-05-08T12:00Z",
        "classType": "M5.2",
    }

    record.update(overrides)

    return normalize_flare(record)


@pytest.mark.parametrize(
    "overrides,expected_reason",
    [
        (
            {"peakTime": "2024-05-08T09:00Z"},
            "begin_time_after_peak_time",
        ),
        (
            {"endTime": "2024-05-08T10:15Z"},
            "peak_time_after_end_time",
        ),
        (
            {"endTime": "2024-05-08T09:00Z"},
            "begin_time_after_end_time",
        ),
        (
            {"submissionTime": "2024-05-08T08:00Z"},
            "begin_time_after_submission_time",
        ),
        (
            {"beginTime": None},
            "missing_begin_time",
        ),
    ],
)

def test_quarantine_invalid_flare(
    overrides,
    expected_reason,
    tmp_path,
):

    invalid = make_flare(**overrides)

    clean = quarantine_invalid_flares(
        pd.DataFrame([invalid]),
        quarantine_dir=tmp_path,
    )

    assert clean.empty

    quarantined = pd.read_parquet(
        tmp_path / "invalid_solar_flares.parquet"
    )

    assert len(quarantined) == 1

    assert expected_reason in quarantined.iloc[0][
        "quarantine_reason"
    ]


def test_valid_flare_preserved(tmp_path):

    valid = make_flare()

    clean = quarantine_invalid_flares(
        pd.DataFrame([valid]),
        quarantine_dir=tmp_path,
    )

    assert len(clean) == 1

    validate_flares(clean)


def test_missing_peak_time_preserved(tmp_path):

    flare = make_flare(peakTime=None)

    clean = quarantine_invalid_flares(
        pd.DataFrame([flare]),
        quarantine_dir=tmp_path,
    )

    assert len(clean) == 1

    assert pd.isna(
        clean.iloc[0]["peak_time"]
    )


def test_quarantine_flare_versions(tmp_path):

    valid = make_flare()

    invalid = make_flare(
        peakTime="2024-05-08T09:00Z"
    )

    clean = quarantine_invalid_flares(
        pd.DataFrame([valid, invalid]),
        quarantine_dir=tmp_path,
    )

    assert clean.empty

    quarantined = pd.read_parquet(
        tmp_path / "invalid_solar_flares.parquet"
    )

    assert len(quarantined) == 2


def test_mixed_flare_records(tmp_path):

    valid = make_flare(flrID="FLR-VALID")

    invalid = make_flare(
        flrID="FLR-INVALID",
        peakTime="2024-05-08T09:00Z",
    )

    clean = quarantine_invalid_flares(
        pd.DataFrame([valid, invalid]),
        quarantine_dir=tmp_path,
    )

    assert len(clean) == 1

    assert clean.iloc[0]["flare_id"] == "FLR-VALID"

    validate_flares(clean)
