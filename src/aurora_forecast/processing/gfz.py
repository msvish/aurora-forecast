
import json
from pathlib import Path

import pandas as pd


def load_raw_data(file_path: Path) -> dict:
    with file_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def validate_raw_data(data: dict) -> None:
    required_fields = {
        "Kp",
        "datetime",
        "status",
        "meta",
    }

    missing_fields = required_fields - data.keys()

    if missing_fields:
        raise ValueError(
            f"Missing required fields: {missing_fields}"
        )

    fields = ["Kp", "datetime", "status"]

    if not all(isinstance(data[field], list) for field in fields):
        raise ValueError("Observation fields must be lists")

    lengths = [len(data[field]) for field in fields]

    if len(set(lengths)) != 1:
        raise ValueError("Observation arrays have different lengths")

    if lengths[0] == 0:
        raise ValueError("Dataset is empty")

    if not isinstance(data["meta"], dict):
        raise ValueError("Invalid metadata")


def transform_data(data: dict) -> pd.DataFrame:
    validate_raw_data(data)

    df = pd.DataFrame({
        "interval_start": pd.to_datetime(
            data["datetime"],
            utc=True,
            errors="raise",
        ),
        "kp": pd.to_numeric(
            data["Kp"],
            errors="raise",
        ).astype("float64"),
        "status": data["status"],
    })

    df["interval_end"] = (
        df["interval_start"] + pd.Timedelta(hours=3)
    )

    df["source"] = data["meta"].get(
        "source",
        "GFZ Potsdam",
    )

    df = df.sort_values("interval_start").reset_index(drop=True)

    validate_processed_data(df)

    return df[
        [
            "interval_start",
            "interval_end",
            "kp",
            "status",
            "source",
        ]
    ]


def validate_processed_data(df: pd.DataFrame) -> None:
    if df["interval_start"].isna().any():
        raise ValueError("Missing timestamps detected")

    if df["kp"].isna().any():
        raise ValueError("Missing Kp values detected")

    if not df["kp"].between(0, 9).all():
        raise ValueError("Kp values must be between 0 and 9")

    if df["interval_start"].duplicated().any():
        raise ValueError("Duplicate timestamps detected")

    if not (
        df["interval_start"]
        == df["interval_start"].dt.floor("3h")
    ).all():
        raise ValueError("Invalid 3-hour interval boundaries")

    time_differences = df["interval_start"].diff().dropna()

    if not (
        time_differences == pd.Timedelta(hours=3)
    ).all():
        raise ValueError("Missing or irregular intervals detected")

    if not df["status"].eq("def").all():
        raise ValueError("Non-definitive observations detected")


def save_processed_data(
    df: pd.DataFrame,
    raw_file_path: Path,
) -> Path:

    directory = Path("data/processed/gfz")
    directory.mkdir(parents=True, exist_ok=True)

    file_path = directory / f"{raw_file_path.stem}.parquet"

    df.to_parquet(
        file_path,
        engine="pyarrow",
        index=False,
    )

    return file_path


def process_file(raw_file_path: Path) -> Path:
    data = load_raw_data(raw_file_path)

    df = transform_data(data)

    output_path = save_processed_data(df, raw_file_path)

    print(f"Processed observations: {len(df)}")
    print(f"Minimum Kp: {df['kp'].min()}")
    print(f"Maximum Kp: {df['kp'].max()}")
    print(f"Average Kp: {df['kp'].mean():.3f}")
    print(f"Saved to: {output_path}")

    return output_path


if __name__ == "__main__":
    raw_file = Path(
        "data/raw/gfz/kp_2024-01-01_2024-01-31.json"
    )

    process_file(raw_file)
