
import json
from collections import Counter
from pathlib import Path

import pandas as pd


RAW_DIR = Path("data/raw/donki")

TIME_FIELDS = [
    "startTime",
    "beginTime",
    "peakTime",
    "endTime",
    "time21_5",
    "submissionTime",
]


def load_events(path: Path) -> list[dict]:

    with path.open("r", encoding="utf-8") as file:
        events = json.load(file)

    if not isinstance(events, list):
        raise ValueError(f"Invalid response: {path}")

    if not all(isinstance(event, dict) for event in events):
        raise ValueError(f"Invalid event structure: {path}")

    return events


def inspect_fields(events: list[dict]) -> None:

    field_counts = Counter()
    null_counts = Counter()
    field_types = {}

    for event in events:

        for key, value in event.items():

            field_counts[key] += 1

            field_types.setdefault(
                key, set()
            ).add(type(value).__name__)

            if value is None:
                null_counts[key] += 1

    print("\n--- Field Coverage ---")

    for field in sorted(field_counts):

        present = field_counts[field]
        missing = len(events) - present
        null = null_counts[field]

        types = ", ".join(
            sorted(field_types[field])
        )

        print(
            f"{field:28} "
            f"present={present:4} "
            f"missing={missing:4} "
            f"null={null:4} "
            f"types={types}"
        )


def inspect_timestamps(events: list[dict]) -> None:

    print("\n--- Timestamp Coverage ---")

    for field in TIME_FIELDS:

        values = [
            event[field]
            for event in events
            if event.get(field) is not None
        ]

        if not values:
            continue

        timestamps = pd.to_datetime(
            values,
            utc=True,
            errors="coerce",
            format="mixed",
        )

        print(f"\nField: {field}")
        print(f"Available: {len(values)}")
        print(f"Invalid: {timestamps.isna().sum()}")
        print(f"Earliest: {timestamps.min()}")
        print(f"Latest: {timestamps.max()}")


def inspect_duplicates(
    events: list[dict],
    id_field: str,
) -> None:

    ids = [
        str(event[id_field])
        for event in events
        if event.get(id_field) is not None
    ]

    counts = Counter(ids)

    duplicates = {
        event_id: count
        for event_id, count in counts.items()
        if count > 1
    }

    print("\n--- Event Identifiers ---")
    print(f"Identifier field: {id_field}")
    print(f"Available identifiers: {len(ids)}")
    print(f"Unique identifiers: {len(counts)}")
    print(f"Repeated identifiers: {len(duplicates)}")

    if duplicates:
        print("\nRepeated identifier examples:")

        for event_id, count in list(
            duplicates.items()
        )[:5]:

            print(f"{event_id}: {count}")


def inspect_submission_delays(
    events: list[dict],
    event_time_field: str,
) -> None:

    if not events:
        return

    df = pd.DataFrame(events)

    required = {
        event_time_field,
        "submissionTime",
    }

    if not required.issubset(df.columns):

        print("\nSubmission delay unavailable")
        return

    event_times = pd.to_datetime(
        df[event_time_field],
        utc=True,
        errors="coerce",
        format="mixed",
    )

    submission_times = pd.to_datetime(
        df["submissionTime"],
        utc=True,
        errors="coerce",
        format="mixed",
    )

    delays = (
        submission_times - event_times
    ).dt.total_seconds() / 3600

    print("\n--- Submission Delays (Hours) ---")
    print(f"Available: {delays.notna().sum()}")
    print(f"Missing: {delays.isna().sum()}")
    print(f"Negative delays: {(delays < 0).sum()}")

    print(
        delays.describe(
            percentiles=[0.5, 0.9, 0.95, 0.99]
        ).round(3).to_string()
    )


def inspect_cme(events: list[dict]) -> None:

    inspect_duplicates(events, "activityID")

    inspect_submission_delays(
        events,
        "startTime",
    )

    analysis_counts = [
        len(event.get("cmeAnalyses") or [])
        for event in events
    ]

    analyses = [
        analysis
        for event in events
        for analysis in (
            event.get("cmeAnalyses") or []
        )
    ]

    print("\n--- Nested CME Analyses ---")
    print(f"CME events: {len(events)}")
    print(f"Total analyses: {len(analyses)}")

    print(
        "Events without analysis: "
        f"{sum(count == 0 for count in analysis_counts)}"
    )

    print(
        "Events with multiple analyses: "
        f"{sum(count > 1 for count in analysis_counts)}"
    )

    if analyses:

        inspect_fields(analyses)
        inspect_timestamps(analyses)

        inspect_submission_delays(
            analyses,
            "time21_5",
        )

        print("\n--- Example Nested Analysis ---")

        print(json.dumps(analyses[0], indent=2))


def inspect_cme_analysis(
    events: list[dict],
) -> None:

    inspect_duplicates(
        events,
        "associatedCMEID",
    )

    inspect_submission_delays(
        events,
        "time21_5",
    )

    df = pd.DataFrame(events)

    numeric_fields = [
        "speed",
        "latitude",
        "longitude",
        "halfAngle",
    ]

    available = [
        field
        for field in numeric_fields
        if field in df.columns
    ]

    if available:

        numeric = df[available].apply(
            pd.to_numeric,
            errors="coerce",
        )

        print("\n--- CME Physical Measurements ---")

        print(
            numeric.describe()
            .round(3)
            .to_string()
        )

    if "isMostAccurate" in df.columns:

        print("\n--- Most Accurate Analysis Flags ---")

        print(
            df["isMostAccurate"]
            .value_counts(dropna=False)
            .to_string()
        )


def inspect_flares(events: list[dict]) -> None:

    inspect_duplicates(events, "flrID")

    inspect_submission_delays(
        events,
        "beginTime",
    )

    classes = Counter()

    for event in events:

        class_type = event.get("classType")

        if class_type:

            classes[
                str(class_type)[0].upper()
            ] += 1

        else:
            classes["Unknown"] += 1

    print("\n--- Flare Classification ---")

    for flare_class, count in sorted(
        classes.items()
    ):

        print(f"{flare_class}: {count}")


def inspect_file(path: Path) -> None:

    events = load_events(path)

    print("\n" + "=" * 80)
    print(f"File: {path}")
    print(f"Total records: {len(events)}")

    if not events:

        print("No events returned")
        return

    inspect_fields(events)
    inspect_timestamps(events)

    endpoint = path.parent.name.lower()

    if endpoint == "cme":

        inspect_cme(events)

    elif endpoint == "cmeanalysis":

        inspect_cme_analysis(events)

    elif endpoint == "flr":

        inspect_flares(events)

    print("\n--- Example Complete Record ---")

    print(
        json.dumps(
            events[0],
            indent=2,
        )
    )


def run_inspection() -> None:

    files = [
        path
        for path in sorted(
            RAW_DIR.rglob("*.json")
        )
        if not path.name.endswith(".meta.json")
    ]

    if not files:

        raise FileNotFoundError(
            "No DONKI data files found"
        )

    print("--- NASA DONKI Inspection ---")
    print(f"Files discovered: {len(files)}")

    for path in files:

        inspect_file(path)

    print("\nInspection completed successfully.")


if __name__ == "__main__":
    run_inspection()
