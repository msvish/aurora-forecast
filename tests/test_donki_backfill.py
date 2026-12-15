
import json

import pytest

from aurora_forecast.ingestion import donki_backfill


def test_total_monthly_batches():

    batches = donki_backfill.generate_monthly_batches(
        2010, 2025
    )

    assert len(batches) == 192


def test_leap_year():

    batches = donki_backfill.generate_monthly_batches(
        2024, 2024
    )

    assert batches[1] == (
        "2024-02-01",
        "2024-02-29",
    )


def test_non_leap_year():

    batches = donki_backfill.generate_monthly_batches(
        2023, 2023
    )

    assert batches[1] == (
        "2023-02-01",
        "2023-02-28",
    )


def test_invalid_year_range():

    with pytest.raises(ValueError):

        donki_backfill.generate_monthly_batches(
            2025, 2010
        )


def test_batch_paths(monkeypatch, tmp_path):

    monkeypatch.setattr(
        donki_backfill,
        "RAW_DIR",
        tmp_path,
    )

    raw_path, metadata_path = (
        donki_backfill.get_batch_paths(
            "FLR",
            "2024-05-01",
            "2024-05-31",
        )
    )

    assert raw_path.name == (
        "flr_2024-05-01_2024-05-31.json"
    )

    assert metadata_path.name == (
        "flr_2024-05-01_2024-05-31.meta.json"
    )


def create_cached_batch(
    monkeypatch,
    tmp_path,
    records,
    count,
):

    monkeypatch.setattr(
        donki_backfill,
        "RAW_DIR",
        tmp_path,
    )

    raw_path, meta_path = (
        donki_backfill.get_batch_paths(
            "FLR",
            "2024-05-01",
            "2024-05-31",
        )
    )

    raw_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    raw_path.write_text(
        json.dumps(records)
    )

    meta_path.write_text(
        json.dumps({
            "endpoint": "FLR",
            "requested_start": "2024-05-01",
            "requested_end": "2024-05-31",
            "event_count": count,
        })
    )


def test_valid_cached_batch(
    monkeypatch, tmp_path
):

    create_cached_batch(
        monkeypatch,
        tmp_path,
        [{"flrID": "FLR-001"}],
        1,
    )

    assert donki_backfill.validate_cached_batch(
        "FLR",
        "2024-05-01",
        "2024-05-31",
    )


def test_invalid_cached_count(
    monkeypatch, tmp_path
):

    create_cached_batch(
        monkeypatch,
        tmp_path,
        [{"flrID": "FLR-001"}],
        10,
    )

    assert not donki_backfill.validate_cached_batch(
        "FLR",
        "2024-05-01",
        "2024-05-31",
    )


def test_valid_empty_batch(
    monkeypatch, tmp_path
):

    create_cached_batch(
        monkeypatch,
        tmp_path,
        [],
        0,
    )

    assert donki_backfill.validate_cached_batch(
        "FLR",
        "2024-05-01",
        "2024-05-31",
    )


def test_retry_success(monkeypatch):

    attempts = []

    def mock_fetch(endpoint, start, end):

        attempts.append(1)

        if len(attempts) == 1:
            raise RuntimeError("Temporary failure")

        return [{"flrID": "FLR-001"}]

    monkeypatch.setattr(
        donki_backfill,
        "fetch_events",
        mock_fetch,
    )

    monkeypatch.setattr(
        donki_backfill.time,
        "sleep",
        lambda seconds: None,
    )

    events = donki_backfill.fetch_with_retry(
        "FLR",
        "2024-05-01",
        "2024-05-31",
    )

    assert len(attempts) == 2
    assert len(events) == 1


def test_retry_exhaustion(monkeypatch):

    attempts = []

    def mock_fetch(*args):

        attempts.append(1)

        raise RuntimeError("API unavailable")

    monkeypatch.setattr(
        donki_backfill,
        "fetch_events",
        mock_fetch,
    )

    monkeypatch.setattr(
        donki_backfill.time,
        "sleep",
        lambda seconds: None,
    )

    with pytest.raises(RuntimeError):

        donki_backfill.fetch_with_retry(
            "FLR",
            "2024-05-01",
            "2024-05-31",
        )

    assert len(attempts) == 3
