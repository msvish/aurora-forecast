
import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    precision_score,
    recall_score,
    confusion_matrix,
)


def evaluate_forecast(
    actual,
    predicted,
    storm_threshold: float = 4.5,
) -> dict:

    actual = np.asarray(
        actual,
        dtype=float,
    )

    predicted = np.asarray(
        predicted,
        dtype=float,
    )

    actual_storm = actual >= storm_threshold

    predicted_storm = (
        predicted >= storm_threshold
    )

    tn, fp, fn, tp = confusion_matrix(
        actual_storm,
        predicted_storm,
        labels=[False, True],
    ).ravel()

    probability_of_detection = (
        tp / (tp + fn)
        if tp + fn > 0
        else 0.0
    )

    false_alarm_rate = (
        fp / (fp + tn)
        if fp + tn > 0
        else 0.0
    )

    tss = (
        probability_of_detection
        - false_alarm_rate
    )

    return {
        "mae": float(
            mean_absolute_error(
                actual,
                predicted,
            )
        ),
        "rmse": float(
            root_mean_squared_error(
                actual,
                predicted,
            )
        ),
        "precision": float(
            precision_score(
                actual_storm,
                predicted_storm,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                actual_storm,
                predicted_storm,
                zero_division=0,
            )
        ),
        "tss": float(tss),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
        "samples": len(actual),
    }
