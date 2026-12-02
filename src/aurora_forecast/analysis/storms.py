
import math


STORM_CATEGORIES = {
    0: "G0",
    1: "G1",
    2: "G2",
    3: "G3",
    4: "G4",
    5: "G5",
}


def kp_to_storm_level(kp: float) -> int:

    if not math.isfinite(kp):
        raise ValueError("Kp must be finite")

    if not 0 <= kp <= 9:
        raise ValueError(
            "Kp must be between 0 and 9"
        )

    # Only Kp 9 qualifies as G5.
    if kp == 9:
        return 5

    rounded_kp = math.floor(kp + 0.5)

    return min(
        4,
        max(0, rounded_kp - 4),
    )


def kp_to_storm_category(kp: float) -> str:

    level = kp_to_storm_level(kp)

    return STORM_CATEGORIES[level]
