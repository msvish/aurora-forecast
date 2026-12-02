
import httpx
import json
from pathlib import Path

BASE_URL = "https://kp.gfz.de/app/json/"


def fetch_kp(start: str, end: str) -> dict:
    params = {
        "start": start,
        "end": end,
        "index": "Kp",
        "status": "def",
    }

    with httpx.Client(timeout=30.0) as client:
        response = client.get(
            BASE_URL,
            params=params,
        )

        response.raise_for_status()

        return response.json()

def save_raw_data(
    data: dict,
    start: str,
    end: str,
) -> Path:
    # Your implementation
    directory = Path("data/raw/gfz")
    directory.mkdir(parents=True, exist_ok=True)

    start_date = start.split("T")[0]
    end_date = end.split("T")[0]

    filename = f"kp_{start_date}_{end_date}.json"
    file_path = directory / filename

    with file_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)

    return file_path

if __name__ == "__main__":
    start = "2024-01-01T00:00:00Z"
    end = "2024-01-31T23:59:59Z"

    data = fetch_kp(start, end)

    path = save_raw_data(data, start, end)

    print(f"Observations: {len(data['Kp'])}")
    print(f"Saved to: {path}")