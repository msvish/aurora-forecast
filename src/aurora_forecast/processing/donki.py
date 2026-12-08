import hashlib
import json
import math
import re
from pathlib import Path

import pandas as pd


RAW_DIR = Path("data/raw/donki")
PROCESSED_DIR = Path("data/processed/donki")

FLARE_CLASS_SCALE = {
    "A": 1e-8,
    "B": 1e-7,
    "C": 1e-6,
    "M": 1e-5,
    "X": 1e-4,
}


def parse_timestamp(value):

    if value is None or value == "":
        return pd.NaT

    return pd.to_datetime(
        value,
        utc=True,
        errors="raise",
    )


def parse_number(value):

    if value is None or value == "":
        return None

    number = float(value)

    if not math.isfinite(number):
        raise ValueError(
            f"Invalid numerical value: {value}"
        )

    return number


def require_id(value):

    if value is None or not str(value).strip():
        raise ValueError("Missing event identifier")

    return str(value).strip()


def stable_id(record: dict) -> str:

    serialized = json.dumps(
        record,
        sort_keys=True,
        default=str,
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def flare_class_to_flux(class_type):

    if class_type is None:
        return None

    match = re.fullmatch(
        r"([ABCMX])(\d+(?:\.\d+)?)",
        str(class_type).strip().upper(),
    )

    if not match:
        raise ValueError(
            f"Invalid flare class: {class_type}"
        )

    flare_class, magnitude = match.groups()

    magnitude = float(magnitude)

    if magnitude <= 0:
        raise ValueError("Invalid flare magnitude")

    return (
        FLARE_CLASS_SCALE[flare_class]
        * magnitude
    )

def normalize_cme_event(event: dict) -> dict:

    cme_id = require_id(
        event.get("activityID")
    )

    record = {
        "cme_id": cme_id,

        "start_time": parse_timestamp(
            event.get("startTime")
        ),

        "submission_time": parse_timestamp(
            event.get("submissionTime")
        ),

        "source_location": event.get(
            "sourceLocation"
        ),

        "active_region": event.get(
            "activeRegionNum"
        ),
    }

    record["record_id"] = stable_id(record)

    return record
def normalize_cme_analysis(
    analysis: dict,
    parent_cme_id: str | None = None,
) -> dict:

    associated_id = analysis.get(
        "associatedCMEID"
    )

    if (
        associated_id
        and parent_cme_id
        and associated_id != parent_cme_id
    ):
        raise ValueError(
            "Conflicting CME identifiers"
        )

    cme_id = require_id(
        associated_id or parent_cme_id
    )

    record = {
        "cme_id": cme_id,

        "submission_time": parse_timestamp(
            analysis.get("submissionTime")
        ),

        "time_at_21_5_rs": parse_timestamp(
            analysis.get("time21_5")
        ),

        "speed_km_s": parse_number(
            analysis.get("speed")
        ),

        "latitude_deg": parse_number(
            analysis.get("latitude")
        ),

        "longitude_deg": parse_number(
            analysis.get("longitude")
        ),

        "half_angle_deg": parse_number(
            analysis.get("halfAngle")
        ),

        "cme_type": analysis.get("type"),

        "measurement_technique": analysis.get(
            "measurementTechnique"
        ),

        "measurement_type": analysis.get(
            "featureCode"
        ),

        "is_most_accurate": analysis.get(
            "isMostAccurate"
        ),
    }

    identity_fields = {
        key: value
        for key, value in record.items()
        if key != "is_most_accurate"
    }

    record["analysis_id"] = stable_id(
        identity_fields
    )

    record["record_id"] = stable_id(record)

    return record


def normalize_flare(event: dict) -> dict:

    class_type = event.get("classType")

    flux = flare_class_to_flux(class_type)

    record = {
        "flare_id": require_id(
            event.get("flrID")
        ),

        "begin_time": parse_timestamp(
            event.get("beginTime")
        ),

        "peak_time": parse_timestamp(
            event.get("peakTime")
        ),

        "end_time": parse_timestamp(
            event.get("endTime")
        ),

        "submission_time": parse_timestamp(
            event.get("submissionTime")
        ),

        "class_type": class_type,

        "peak_flux_w_m2": flux,

        "log_peak_flux": (
            math.log10(flux)
            if flux is not None
            else None
        ),

        "source_location": event.get(
            "sourceLocation"
        ),

        "active_region": event.get(
            "activeRegionNum"
        ),
    }

    record["record_id"] = stable_id(record)

    return record

def validate_range(
    df: pd.DataFrame,
    column: str,
    minimum: float,
    maximum: float,
) -> None:

    if df.empty:
        return

    values = df[column].dropna()

    invalid = values[
        (values < minimum)
        | (values > maximum)
    ]

    if not invalid.empty:
        raise ValueError(
            f"Invalid {column}: "
            f"{invalid.tolist()[:5]}"
        )


def validate_cme_events(
    df: pd.DataFrame,
) -> None:

    if df.empty:
        return

    if df["start_time"].isna().any():
        raise ValueError(
            "Missing CME start time"
        )

    valid = df["submission_time"].notna()

    invalid = (
        df.loc[valid, "submission_time"]
        < df.loc[valid, "start_time"]
    )

    if invalid.any():
        raise ValueError(
            "CME submission precedes start time"
        )


def validate_cme_analyses(
    df: pd.DataFrame,
) -> None:

    if df.empty:
        return

    validate_range(
        df, "latitude_deg", -90, 90
    )

    validate_range(
        df, "longitude_deg", -360, 360
    )

    validate_range(
        df, "half_angle_deg", 0, 180
    )

    speed = df["speed_km_s"].dropna()

    if (speed <= 0).any():
        raise ValueError(
            "CME speed must be positive"
        )


def validate_flares(
    df: pd.DataFrame,
) -> None:

    if df.empty:
        return

    if df["begin_time"].isna().any():
        raise ValueError(
            "Missing flare begin time"
        )

    for earlier, later in [
        ("begin_time", "peak_time"),
        ("peak_time", "end_time"),
        ("begin_time", "end_time"),
        ("begin_time", "submission_time"),
    ]:

        available = (
            df[earlier].notna()
            & df[later].notna()
        )

        invalid = (
            df.loc[available, earlier]
            > df.loc[available, later]
        )

        if invalid.any():
            raise ValueError(
                f"Invalid timestamp order: "
                f"{earlier}, {later}"
            )

    flux = df["peak_flux_w_m2"].dropna()

    if (flux <= 0).any():
        raise ValueError(
            "Flare flux must be positive"
        )
def load_raw_events(
    endpoint: str,
    raw_dir: Path = RAW_DIR,
) -> list[dict]:

    directory = raw_dir / endpoint.lower()

    files = sorted(
        path
        for path in directory.glob("*.json")
        if not path.name.endswith(".meta.json")
    )

    if not files:
        raise FileNotFoundError(
            f"No raw files for {endpoint}"
        )

    events = []

    for path in files:

        with path.open(
            "r",
            encoding="utf-8",
        ) as file:

            records = json.load(file)

        if not isinstance(records, list):
            raise ValueError(
                f"Invalid JSON structure: {path}"
            )

        if not all(
            isinstance(record, dict)
            for record in records
        ):
            raise ValueError(
                f"Invalid records: {path}"
            )

        events.extend(records)

    return events


def build_dataframe(
    records: list[dict],
    columns: list[str],
) -> pd.DataFrame:

    df = pd.DataFrame(
        records,
        columns=columns,
    )

    df = df.drop_duplicates(
        subset=["record_id"]
    )

    return df.reset_index(drop=True)


def save_dataframe(
    df: pd.DataFrame,
    path: Path,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(
        ".parquet.tmp"
    )

    df.to_parquet(
        temporary_path,
        index=False,
    )

    temporary_path.replace(path)

    print(
        f"Saved {len(df)} records to {path}"
    )

def load_raw_events(
    endpoint: str,
    raw_dir: Path = RAW_DIR,
) -> list[dict]:

    directory = raw_dir / endpoint.lower()

    files = sorted(
        path
        for path in directory.glob("*.json")
        if not path.name.endswith(".meta.json")
    )

    if not files:
        raise FileNotFoundError(
            f"No raw files for {endpoint}"
        )

    events = []

    for path in files:

        with path.open(
            "r",
            encoding="utf-8",
        ) as file:

            records = json.load(file)

        if not isinstance(records, list):
            raise ValueError(
                f"Invalid JSON structure: {path}"
            )

        if not all(
            isinstance(record, dict)
            for record in records
        ):
            raise ValueError(
                f"Invalid records: {path}"
            )

        events.extend(records)

    return events


def build_dataframe(
    records: list[dict],
    columns: list[str],
) -> pd.DataFrame:

    df = pd.DataFrame(
        records,
        columns=columns,
    )

    df = df.drop_duplicates(
        subset=["record_id"]
    )

    return df.reset_index(drop=True)


def save_dataframe(
    df: pd.DataFrame,
    path: Path,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(
        ".parquet.tmp"
    )

    df.to_parquet(
        temporary_path,
        index=False,
    )

    temporary_path.replace(path)

    print(
        f"Saved {len(df)} records to {path}"
    )

def process_donki(
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
) -> None:

    raw_cmes = load_raw_events(
        "CME", raw_dir
    )

    raw_analyses = load_raw_events(
        "CMEAnalysis", raw_dir
    )

    raw_flares = load_raw_events(
        "FLR", raw_dir
    )

    cme_records = []
    analysis_records = []
    flare_records = []

    for event in raw_cmes:

        normalized = normalize_cme_event(
            event
        )

        cme_records.append(normalized)

        for analysis in (
            event.get("cmeAnalyses") or []
        ):

            analysis_records.append(
                normalize_cme_analysis(
                    analysis,
                    parent_cme_id=normalized["cme_id"],
                )
            )

    for analysis in raw_analyses:

        analysis_records.append(
            normalize_cme_analysis(analysis)
        )

    for flare in raw_flares:

        flare_records.append(
            normalize_flare(flare)
        )

    cme_df = build_dataframe(
        cme_records,
        columns=[
            "cme_id",
            "start_time",
            "submission_time",
            "source_location",
            "active_region",
            "record_id",
        ],
    )

    analysis_df = build_dataframe(
        analysis_records,
        columns=[
            "cme_id",
            "submission_time",
            "time_at_21_5_rs",
            "speed_km_s",
            "latitude_deg",
            "longitude_deg",
            "half_angle_deg",
            "cme_type",
            "measurement_technique",
            "measurement_type",
            "is_most_accurate",
            "analysis_id",
            "record_id",
        ],
    )

    flare_df = build_dataframe(
        flare_records,
        columns=[
            "flare_id",
            "begin_time",
            "peak_time",
            "end_time",
            "submission_time",
            "class_type",
            "peak_flux_w_m2",
            "log_peak_flux",
            "source_location",
            "active_region",
            "record_id",
        ],
    )

    # Enforce consistent timestamp dtypes.
    for df in [cme_df, analysis_df, flare_df]:

        for column in df.columns:

            if (
                column.endswith("_time")
                or column == "time_at_21_5_rs"
            ):

                df[column] = pd.to_datetime(
                    df[column],
                    utc=True,
                )

    # Enforce numerical dtypes, even when empty.
    for column in [
        "speed_km_s",
        "latitude_deg",
        "longitude_deg",
        "half_angle_deg",
    ]:

        analysis_df[column] = pd.to_numeric(
            analysis_df[column]
        ).astype("float64")

    for column in [
        "peak_flux_w_m2",
        "log_peak_flux",
    ]:

        flare_df[column] = pd.to_numeric(
            flare_df[column]
        ).astype("float64")

    validate_cme_events(cme_df)
    validate_cme_analyses(analysis_df)
    validate_flares(flare_df)

    print("\n--- DONKI Processing Summary ---")

    print(f"Raw CME events: {len(raw_cmes)}")

    print(
        f"Raw standalone analyses: "
        f"{len(raw_analyses)}"
    )

    print(f"Raw solar flares: {len(raw_flares)}")

    print(
        f"\nNormalized CME records: "
        f"{len(cme_df)}"
    )

    print(
        f"Normalized analysis records: "
        f"{len(analysis_df)}"
    )

    print(
        f"Normalized flare records: "
        f"{len(flare_df)}"
    )

    print(
        f"Duplicate analysis records removed: "
        f"{len(analysis_records) - len(analysis_df)}"
    )

    print("\n--- Data Availability ---")

    for name, df in [
        ("CME events", cme_df),
        ("CME analyses", analysis_df),
        ("Solar flares", flare_df),
    ]:

        missing = df["submission_time"].isna().sum()

        print(
            f"{name}: "
            f"{missing}/{len(df)} "
            f"missing submission timestamps"
        )

    orphan_analyses = ~analysis_df[
        "cme_id"
    ].isin(cme_df["cme_id"])

    print(
        f"Analyses without matching CME: "
        f"{orphan_analyses.sum()}"
    )

    print()

    save_dataframe(
        cme_df,
        processed_dir / "cme_events.parquet",
    )

    save_dataframe(
        analysis_df,
        processed_dir / "cme_analyses.parquet",
    )

    save_dataframe(
        flare_df,
        processed_dir / "solar_flares.parquet",
    )


if __name__ == "__main__":
    process_donki()