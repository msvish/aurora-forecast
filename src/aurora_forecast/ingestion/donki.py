
import argparse
import json
import os
from datetime import date, datetime, timezone
from pathlib import Path

import httpx
from dotenv import load_dotenv


load_dotenv()

BASE_URL = "https://ccmc.gsfc.nasa.gov/DONKI-API/get"

RAW_DIR = Path("data/raw/donki")

SUPPORTED_ENDPOINTS = {
    "CME",
    "CMEAnalysis",
    "FLR",
}


def get_api_key() -> str:

    api_key = os.getenv("NASA_API_KEY")

    if not api_key:
        raise RuntimeError(
            "NASA_API_KEY is missing. "
            "Set it in your .env file."
        )

    return api_key



def fetch_events(
    endpoint: str,
    start: str,
    end: str,
) -> list[dict]:

    if endpoint not in SUPPORTED_ENDPOINTS:
        raise ValueError(
            f"Unsupported endpoint: {endpoint}"
        )

    start_date = date.fromisoformat(start)
    end_date = date.fromisoformat(end)

    if start_date > end_date:
        raise ValueError("Invalid date range")

    params = {
        "startDate": start,
        "endDate": end,
    }

    if endpoint == "CMEAnalysis":
        params.update({
            "mostAccurateOnly": "false",
            "completeEntryOnly": "false",
        })

    url = f"{BASE_URL}/{endpoint}"

    with httpx.Client(
        timeout=60.0,
        follow_redirects=True,
    ) as client:

        response = client.get(
            url,
            params=params,
        )

        print(f"Request URL: {response.request.url}")
        print(f"HTTP Status: {response.status_code}")

        response.raise_for_status()

        data = response.json()

    if not isinstance(data, list):
        raise ValueError(
            "Expected a list of DONKI events"
        )

    if not all(
        isinstance(event, dict)
        for event in data
    ):
        raise ValueError("Invalid event structure")

    return data



def write_json_atomic(
    data,
    path: Path,
) -> None:

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
        )

    temporary_path.replace(path)


def save_raw_events(
    events: list[dict],
    endpoint: str,
    start: str,
    end: str,
    retrieved_at: datetime,
) -> Path:

    directory = RAW_DIR / endpoint.lower()

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    filename = (
        f"{endpoint.lower()}_{start}_{end}"
    )

    file_path = directory / f"{filename}.json"

    metadata_path = (
        directory / f"{filename}.meta.json"
    )

    write_json_atomic(
        events,
        file_path,
    )

    metadata = {
        "source": "NASA DONKI",
        "endpoint": endpoint,
        "requested_start": start,
        "requested_end": end,
        "retrieved_at": retrieved_at.isoformat(),
        "event_count": len(events),
    }

    write_json_atomic(
        metadata,
        metadata_path,
    )

    return file_path


def ingest_events(
    endpoint: str,
    start: str,
    end: str,
) -> Path:

    events = fetch_events(
        endpoint,
        start,
        end,
    )

    retrieved_at = datetime.now(
        timezone.utc
    )

    path = save_raw_events(
        events,
        endpoint,
        start,
        end,
        retrieved_at,
    )

    print(f"Endpoint: {endpoint}")
    print(f"Period: {start} to {end}")
    print(f"Events: {len(events)}")
    print(f"Saved to: {path}")

    return path


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="NASA DONKI data ingestion"
    )

    parser.add_argument(
        "--endpoint",
        choices=sorted(SUPPORTED_ENDPOINTS),
        required=True,
    )

    parser.add_argument(
        "--start",
        required=True,
    )

    parser.add_argument(
        "--end",
        required=True,
    )

    args = parser.parse_args()

    ingest_events(
        args.endpoint,
        args.start,
        args.end,
    )
