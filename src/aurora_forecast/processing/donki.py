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


def ensure_utc_timestamps(
    df: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:
    """Normalize timestamp columns, including all-NaT columns."""
    df = df.copy()
    for column in columns:
        df[column] = pd.to_datetime(
            df[column], utc=True, errors="raise", format="mixed"
        )
    return df


def validate_cme_events(
    df: pd.DataFrame,
) -> None:

    df = ensure_utc_timestamps(df, ["start_time", "submission_time"])

    if df.empty:
        return

    if df["start_time"].isna().any():
        raise ValueError(
            "Missing CME start time"
        )

    invalid = (
        df["submission_time"].notna()
        & (
            df["submission_time"]
            < df["start_time"]
        )
    )

    if invalid.any():
        raise ValueError(
            "CME submission precedes start time"
        )


def quarantine_invalid_cme_events(
    cme_df: pd.DataFrame,
    analysis_df: pd.DataFrame,
    quarantine_dir: Path = Path(
        "data/quarantine/donki"
    ),
) -> tuple[pd.DataFrame, pd.DataFrame]:

    cme_df = ensure_utc_timestamps(cme_df, ["start_time", "submission_time"])

    invalid_mask = (
        cme_df["submission_time"].notna()
        & (
            cme_df["submission_time"]
            < cme_df["start_time"]
        )
    )

    invalid_ids = set(
        cme_df.loc[invalid_mask, "cme_id"]
    )

    # Conservatively quarantine all versions
    # of an affected CME.
    event_mask = cme_df["cme_id"].isin(
        invalid_ids
    )

    analysis_mask = analysis_df["cme_id"].isin(
        invalid_ids
    )

    quarantined_events = cme_df.loc[
        event_mask
    ].copy()

    quarantined_analyses = analysis_df.loc[
        analysis_mask
    ].copy()

    quarantined_events[
        "quarantine_reason"
    ] = "inconsistent_cme_submission_time"

    quarantined_analyses[
        "quarantine_reason"
    ] = "invalid_parent_cme_timestamp"

    quarantined_events["delay_hours"] = (
        quarantined_events["submission_time"]
        - quarantined_events["start_time"]
    ).dt.total_seconds() / 3600

    clean_events = cme_df.loc[
        ~event_mask
    ].copy().reset_index(drop=True)

    clean_analyses = analysis_df.loc[
        ~analysis_mask
    ].copy().reset_index(drop=True)

    quarantine_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_dataframe(
        quarantined_events,
        quarantine_dir
        / "invalid_cme_events.parquet",
    )

    save_dataframe(
        quarantined_analyses,
        quarantine_dir
        / "invalid_cme_analyses.parquet",
    )

    print("\n--- CME Data Quality Summary ---")

    print(f"Original CME records: {len(cme_df)}")

    print(
        f"Invalid CME timestamps: "
        f"{invalid_mask.sum()}"
    )

    print(
        f"Quarantined CME IDs: "
        f"{len(invalid_ids)}"
    )

    print(
        f"Quarantined CME records: "
        f"{len(quarantined_events)}"
    )

    print(
        f"Quarantined CME analyses: "
        f"{len(quarantined_analyses)}"
    )

    print(
        f"Remaining CME records: "
        f"{len(clean_events)}"
    )

    print(
        f"Remaining CME analyses: "
        f"{len(clean_analyses)}"
    )

    return clean_events, clean_analyses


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

    df = ensure_utc_timestamps(
        df, ["begin_time", "peak_time", "end_time", "submission_time"]
    )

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


def clean_cme_coordinates(
    df: pd.DataFrame,
    report_dir: Path = Path("reports/donki"),
) -> pd.DataFrame:

    df = df.copy()

    report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    coordinate_columns = [
        "latitude_deg",
        "longitude_deg",
    ]

    quality_records = []

    print("\n--- CME Coordinate Cleaning ---")

    for column in coordinate_columns:

        sentinel_mask = df[column].isin([
            999.0,
            -999.0,
        ])

        affected = df.loc[
            sentinel_mask,
            [
                "cme_id",
                "analysis_id",
                "record_id",
                column,
            ],
        ].copy()

        affected = affected.rename(
            columns={column: "original_value"}
        )

        affected["field"] = column

        affected["reason"] = (
            "invalid_coordinate_placeholder"
        )

        quality_records.append(affected)

        # Preserve a data-quality indicator.
        df[f"{column}_placeholder"] = (
            sentinel_mask.astype("int8")
        )

        # Convert invalid coordinates to missing.
        df.loc[sentinel_mask, column] = float("nan")

        print(f"\nColumn: {column}")

        print(
            f"Placeholders converted: "
            f"{sentinel_mask.sum()}"
        )

        print(
            f"Total missing after cleaning: "
            f"{df[column].isna().sum()}"
        )

    quality_df = pd.concat(
        quality_records,
        ignore_index=True,
    )

    quality_df.to_csv(
        report_dir / "cme_coordinate_corrections.csv",
        index=False,
    )

    print(
        f"\nTotal coordinate corrections: "
        f"{len(quality_df)}"
    )

    print(
        "Coordinate audit saved to: "
        f"{report_dir / 'cme_coordinate_corrections.csv'}"
    )

    return df


def quarantine_invalid_flares(
    flare_df: pd.DataFrame,
    quarantine_dir: Path = Path(
        "data/quarantine/donki"
    ),
) -> pd.DataFrame:

    df = ensure_utc_timestamps(
        flare_df, ["begin_time", "peak_time", "end_time", "submission_time"]
    )

    timestamp_pairs = [
        ("begin_time", "peak_time"),
        ("peak_time", "end_time"),
        ("begin_time", "end_time"),
        ("begin_time", "submission_time"),
    ]


    invalid_mask = df["begin_time"].isna()

    reasons = pd.Series(
        "",
        index=df.index,
        dtype="object",
    )

    reasons.loc[invalid_mask] = (
        "missing_begin_time;"
    )

    print("\n--- Solar Flare Data Quality ---")
    print(f"Original flare records: {len(df)}")

    for earlier, later in timestamp_pairs:

        available = (
            df[earlier].notna()
            & df[later].notna()
        )

        violations = (
            available
            & (df[earlier] > df[later])
        )

        reasons.loc[violations] += (
            f"{earlier}_after_{later};"
        )

        invalid_mask |= violations

        print(
            f"{earlier} > {later}: "
            f"{violations.sum()}"
        )

    # Quarantine all versions of affected flares.
    invalid_ids = set(
        df.loc[invalid_mask, "flare_id"]
    )

    quarantine_mask = df["flare_id"].isin(
        invalid_ids
    )

    quarantined = df.loc[
        quarantine_mask
    ].copy()

    quarantined["quarantine_reason"] = (
        reasons.loc[quarantine_mask]
        .str.rstrip(";")
        .replace(
            "",
            "invalid_flare_record_version",
        )
    )

    clean = df.loc[
        ~quarantine_mask
    ].copy().reset_index(drop=True)

    quarantine_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_dataframe(
        quarantined,
        quarantine_dir
        / "invalid_solar_flares.parquet",
    )

    quarantined.to_csv(
        quarantine_dir
        / "invalid_solar_flares.csv",
        index=False,
    )

    print(
        f"\nInvalid flare timestamps: "
        f"{invalid_mask.sum()}"
    )

    print(
        f"Quarantined flare IDs: "
        f"{len(invalid_ids)}"
    )

    print(
        f"Quarantined flare records: "
        f"{len(quarantined)}"
    )

    print(
        f"Remaining flare records: "
        f"{len(clean)}"
    )

    if len(df) > 0:

        print(
            "Quarantined percentage: "
            f"{len(quarantined) / len(df) * 100:.4f}%"
        )

    if not quarantined.empty:

        print("\n--- Invalid Flare Examples ---")

        print(
            quarantined[
                [
                    "flare_id",
                    "begin_time",
                    "peak_time",
                    "end_time",
                    "submission_time",
                    "class_type",
                    "quarantine_reason",
                ]
            ].head(20).to_string(index=False)
        )

    return clean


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

    # Stage 1: Quarantine invalid CME events.
    cme_df, analysis_df = quarantine_invalid_cme_events(
        cme_df,
        analysis_df,
    )

    # Stage 2: Clean invalid CME coordinates.
    analysis_df = clean_cme_coordinates(
        analysis_df
    )

    # Stage 3: Quarantine invalid solar flares.
    flare_df = quarantine_invalid_flares(
        flare_df
    )

    # Stage 4: Strict validation.
    validate_cme_events(cme_df)
    validate_cme_analyses(analysis_df)
    validate_flares(flare_df)

    print("\n--- DONKI Processing Summary ---")

    print(f"Raw CME events: {len(raw_cmes)}")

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