
import argparse
import json
import logging
import time
from calendar import monthrange
from datetime import date, datetime, timezone
from pathlib import Path

import httpx
import pandas as pd

from aurora_forecast.ingestion.gfz import fetch_kp
from aurora_forecast.processing.gfz import transform_data


RAW_DIR = Path("data/raw/gfz")
PROCESSED_DIR = Path("data/processed/gfz")

MAX_RETRIES = 3
REQUEST_DELAY = 1.0

logger = logging.getLogger(__name__)


def generate_monthly_batches(
    start_year: int,
    end_year: int,
):
    if start_year > end_year:
        raise ValueError("Invalid year range")

    for year in range(start_year, end_year + 1):
        for month in range(1, 13):

            last_day = monthrange(year, month)[1]

            start = date(year, month, 1)
            end = date(year, month, last_day)

            yield (
                f"{start.isoformat()}T00:00:00Z",
                f"{end.isoformat()}T23:59:59Z",
            )


def fetch_with_retry(
    start: str,
    end: str,
) -> dict:

    for attempt in range(MAX_RETRIES + 1):

        try:
            return fetch_kp(start, end)

        except httpx.HTTPStatusError as error:
            status = error.response.status_code

            if status != 429 and status < 500:
                raise

            if attempt == MAX_RETRIES:
                raise

        except httpx.TransportError:
            if attempt == MAX_RETRIES:
                raise

        delay = 2 ** attempt

        logger.warning(
            "Request failed. Retrying in %s seconds",
            delay,
        )

        time.sleep(delay)

    raise RuntimeError("Maximum retries exceeded")


def get_batch_filename(
    start: str,
    end: str,
) -> str:

    start_date = start.split("T")[0]
    end_date = end.split("T")[0]

    return f"kp_{start_date}_{end_date}"


def validate_batch_coverage(
    df: pd.DataFrame,
    start: str,
    end: str,
) -> None:

    expected = pd.date_range(
        start=pd.Timestamp(start),
        end=pd.Timestamp(end),
        freq="3h",
    )

    actual = pd.DatetimeIndex(
        df["interval_start"]
    )

    if not actual.equals(expected):
        raise ValueError(
            "Dataset does not cover the complete "
            "requested date range"
        )


def write_json_atomic(
    data: dict,
    path: Path,
) -> None:

    temporary_path = path.with_suffix(".tmp")

    with temporary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(data, file, indent=4)

    temporary_path.replace(path)


def process_batch(
    start: str,
    end: str,
) -> tuple[str, int]:

    filename = get_batch_filename(start, end)

    raw_path = RAW_DIR / f"{filename}.json"

    processed_path = (
        PROCESSED_DIR / f"{filename}.parquet"
    )

    metadata_path = RAW_DIR / f"{filename}.meta.json"

    # Reuse an existing raw response if it is valid.
    if raw_path.exists():
        try:
            with raw_path.open(
                "r",
                encoding="utf-8",
            ) as file:
                data = json.load(file)

            df = transform_data(data)

            validate_batch_coverage(df, start, end)

        except (ValueError, TypeError, KeyError, OSError):
            logger.warning(
                "Invalid cached data: %s",
                raw_path,
            )

            data = None
    else:
        data = None

    # Check whether the processed batch is complete.
    if data is not None and processed_path.exists():

        try:
            existing_df = pd.read_parquet(
                processed_path
            )

            validate_batch_coverage(
                existing_df,
                start,
                end,
            )

            pd.testing.assert_frame_equal(
                existing_df,
                df,
            )

            return "skipped", len(existing_df)

        except (
            ValueError,
            AssertionError,
            TypeError,
            KeyError,
            OSError,
        ):
            logger.warning(
                "Rebuilding processed file: %s",
                processed_path,
            )

    # Download only if a valid raw response is unavailable.
    if data is None:

        data = fetch_with_retry(start, end)

        retrieved_at = datetime.now(
            timezone.utc
        ).isoformat()

        df = transform_data(data)

        validate_batch_coverage(df, start, end)

        write_json_atomic(data, raw_path)

        metadata = {
            "source": "GFZ Potsdam",
            "index": "Kp",
            "requested_start": start,
            "requested_end": end,
            "retrieved_at": retrieved_at,
            "observations": len(df),
            "license": data["meta"].get("license"),
        }

        write_json_atomic(metadata, metadata_path)

        time.sleep(REQUEST_DELAY)

    # Write processed output atomically.
    temporary_path = processed_path.with_suffix(
        ".tmp"
    )

    df.to_parquet(
        temporary_path,
        engine="pyarrow",
        index=False,
    )

    temporary_path.replace(processed_path)

    return "processed", len(df)


def run_backfill(
    start_year: int,
    end_year: int,
) -> None:

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    batches = list(
        generate_monthly_batches(
            start_year,
            end_year,
        )
    )

    total_batches = len(batches)

    processed = 0
    skipped = 0
    failed = []
    total_observations = 0

    logger.info(
        "Starting backfill: %s monthly batches",
        total_batches,
    )

    for index, (start, end) in enumerate(
        batches,
        start=1,
    ):

        try:
            status, count = process_batch(
                start,
                end,
            )

            total_observations += count

            if status == "skipped":
                skipped += 1
            else:
                processed += 1

            logger.info(
                "[%s/%s] %s | %s | %s observations",
                index,
                total_batches,
                start[:7],
                status.upper(),
                count,
            )

        except Exception:
            failed.append((start, end))

            logger.exception(
                "Failed batch: %s to %s",
                start,
                end,
            )

    print("\n--- Backfill Summary ---")
    print(f"Total batches: {total_batches}")
    print(f"Processed: {processed}")
    print(f"Skipped: {skipped}")
    print(f"Failed: {len(failed)}")
    print(f"Total observations: {total_observations}")

    if failed:
        print("\nFailed date ranges:")

        for start, end in failed:
            print(f"{start} -> {end}")

        raise RuntimeError(
            f"{len(failed)} batches failed"
        )


if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Backfill historical GFZ Kp data"
    )

    parser.add_argument(
        "--start-year",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--end-year",
        type=int,
        required=True,
    )

    args = parser.parse_args()

    run_backfill(
        args.start_year,
        args.end_year,
    )
