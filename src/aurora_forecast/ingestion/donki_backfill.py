
import argparse
import calendar
import json
import time

from datetime import datetime, timezone
from pathlib import Path

from aurora_forecast.ingestion.donki import (
    fetch_events,
    save_raw_events,
    write_json_atomic,
)


RAW_DIR = Path("data/raw/donki")
REPORT_DIR = Path("reports/donki")

ENDPOINTS = (
    "CME",
    "CMEAnalysis",
    "FLR",
)

MAX_RETRIES = 3
REQUEST_DELAY = 1.0


def generate_monthly_batches(
    start_year: int,
    end_year: int,
) -> list[tuple[str, str]]:

    if start_year > end_year:
        raise ValueError("Invalid year range")

    batches = []

    for year in range(start_year, end_year + 1):

        for month in range(1, 13):

            last_day = calendar.monthrange(
                year, month
            )[1]

            start = f"{year}-{month:02d}-01"

            end = (
                f"{year}-{month:02d}-{last_day:02d}"
            )

            batches.append((start, end))

    return batches


def get_batch_paths(
    endpoint: str,
    start: str,
    end: str,
) -> tuple[Path, Path]:

    directory = RAW_DIR / endpoint.lower()

    filename = (
        f"{endpoint.lower()}_{start}_{end}"
    )

    return (
        directory / f"{filename}.json",
        directory / f"{filename}.meta.json",
    )


def validate_cached_batch(
    endpoint: str,
    start: str,
    end: str,
) -> bool:

    raw_path, meta_path = get_batch_paths(
        endpoint, start, end
    )

    if not raw_path.exists():
        return False

    if not meta_path.exists():
        return False

    try:

        with raw_path.open(
            encoding="utf-8"
        ) as file:

            records = json.load(file)

        with meta_path.open(
            encoding="utf-8"
        ) as file:

            metadata = json.load(file)

        if not isinstance(records, list):
            return False

        if not isinstance(metadata, dict):
            return False

        if not all(
            isinstance(record, dict)
            for record in records
        ):
            return False

        return (
            metadata.get("endpoint") == endpoint
            and metadata.get("requested_start") == start
            and metadata.get("requested_end") == end
            and metadata.get("event_count") == len(records)
        )

    except (
        OSError,
        ValueError,
        TypeError,
    ):

        return False


def fetch_with_retry(
    endpoint: str,
    start: str,
    end: str,
) -> list[dict]:

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            return fetch_events(
                endpoint,
                start,
                end,
            )

        except Exception as error:

            print(
                f"  Attempt {attempt}/{MAX_RETRIES} "
                f"failed: {error}"
            )

            if attempt == MAX_RETRIES:
                raise

            wait = 2 ** attempt

            print(f"  Retrying in {wait} seconds")

            time.sleep(wait)

    raise RuntimeError("Unexpected retry failure")


def process_batch(
    endpoint: str,
    start: str,
    end: str,
    force: bool = False,
) -> dict:

    if not force and validate_cached_batch(
        endpoint, start, end
    ):

        raw_path, _ = get_batch_paths(
            endpoint, start, end
        )

        with raw_path.open(
            encoding="utf-8"
        ) as file:

            events = json.load(file)

        return {
            "endpoint": endpoint,
            "start": start,
            "end": end,
            "status": "skipped",
            "event_count": len(events),
        }

    try:

        events = fetch_with_retry(
            endpoint,
            start,
            end,
        )

        save_raw_events(
            events,
            endpoint,
            start,
            end,
            datetime.now(timezone.utc),
        )

        result = {
            "endpoint": endpoint,
            "start": start,
            "end": end,
            "status": "processed",
            "event_count": len(events),
        }

    except Exception as error:

        result = {
            "endpoint": endpoint,
            "start": start,
            "end": end,
            "status": "failed",
            "event_count": None,
            "error": str(error),
        }

    time.sleep(REQUEST_DELAY)

    return result


def run_backfill(
    start_year: int,
    end_year: int,
    endpoints: tuple[str, ...] = ENDPOINTS,
    force: bool = False,
) -> list[dict]:

    batches = generate_monthly_batches(
        start_year,
        end_year,
    )

    total = len(batches) * len(endpoints)

    results = []

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest_path = REPORT_DIR / (
        f"backfill_{start_year}_{end_year}_"
        f"{'-'.join(endpoints)}.json"
    )

    print("\n--- NASA DONKI Backfill ---")

    print(f"Years: {start_year}–{end_year}")
    print(f"Endpoints: {', '.join(endpoints)}")
    print(f"Total batches: {total}\n")

    for endpoint in endpoints:

        for start, end in batches:

            current = len(results) + 1

            print(
                f"[{current}/{total}] "
                f"{endpoint} {start} to {end}"
            )

            result = process_batch(
                endpoint,
                start,
                end,
                force=force,
            )

            results.append(result)

            print(
                f"  Status: {result['status']} | "
                f"Records: {result['event_count']}"
            )

            # Persist progress after every batch.
            write_json_atomic(
                results,
                manifest_path,
            )

    print("\n--- Backfill Summary ---")

    for endpoint in endpoints:

        subset = [
            result
            for result in results
            if result["endpoint"] == endpoint
        ]

        processed = sum(
            r["status"] == "processed"
            for r in subset
        )

        skipped = sum(
            r["status"] == "skipped"
            for r in subset
        )

        failed = sum(
            r["status"] == "failed"
            for r in subset
        )

        empty = sum(
            r["status"] != "failed"
            and r["event_count"] == 0
            for r in subset
        )

        observations = sum(
            r["event_count"] or 0
            for r in subset
        )

        print(f"\nEndpoint: {endpoint}")
        print(f"Processed: {processed}")
        print(f"Skipped: {skipped}")
        print(f"Failed: {failed}")
        print(f"Empty batches: {empty}")
        print(f"Total raw records: {observations}")

    print(f"\nManifest saved to: {manifest_path}")

    return results


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="NASA DONKI historical backfill"
    )

    parser.add_argument(
        "--start-year",
        type=int,
        default=2010,
    )

    parser.add_argument(
        "--end-year",
        type=int,
        default=2025,
    )

    parser.add_argument(
        "--endpoints",
        nargs="+",
        choices=ENDPOINTS,
        default=list(ENDPOINTS),
    )

    parser.add_argument(
        "--force",
        action="store_true",
    )

    args = parser.parse_args()

    results = run_backfill(
        args.start_year,
        args.end_year,
        endpoints=tuple(args.endpoints),
        force=args.force,
    )

    if any(
        result["status"] == "failed"
        for result in results
    ):

        raise SystemExit(1)
