"""Select loss thresholds on a separate cohort of known non-members."""

from bisect import bisect_right
from itertools import groupby
from math import isfinite


def validate_targets(targets: tuple[float, ...]) -> None:
    if not targets or any(not isfinite(target) or not 0 < target < 1 for target in targets):
        raise ValueError("FPR targets must be strictly between 0 and 1")
    if len(set(targets)) != len(targets):
        raise ValueError("FPR targets must be distinct")


def select_cutoffs(
    calibration: tuple[float, ...], targets: tuple[float, ...],
) -> list[tuple[int, float | None]]:
    """Return each cap's calibration count and inclusive cutoff, or None for all-negative."""
    thresholds = []
    seen = 0
    for loss, ties in groupby(sorted(calibration)):
        seen += sum(1 for _ in ties)
        thresholds.append((seen, loss))
    size = len(calibration)
    cutoffs = []
    for target in targets:
        # Compare in empirical rate space, including equality, as on the ROC.
        eligible = bisect_right(thresholds, target, key=lambda point: point[0] / size)
        cutoffs.append(thresholds[eligible - 1] if eligible else (0, None))
    return cutoffs


def calibrated_points(
    forget: tuple[float, ...],
    holdout: tuple[float, ...],
    calibration: tuple[float, ...],
    targets: tuple[float, ...],
) -> list[dict]:
    """Select inclusive thresholds on calibration and measure on separate examples.

    A complete block of tied calibration losses must fit inside the budget.
    If no block fits, use the all-negative rule.
    """
    ordered_forget = sorted(forget)
    ordered_holdout = sorted(holdout)
    results = []
    for target, (selected_count, threshold) in zip(targets, select_cutoffs(calibration, targets)):
        if threshold is not None:
            true_positives = bisect_right(ordered_forget, threshold)
            false_positives = bisect_right(ordered_holdout, threshold)
        else:
            true_positives = false_positives = 0
        results.append({
            "target_fpr": target,
            "calibration_false_positives": selected_count,
            "false_positives": false_positives,
            "true_positives": true_positives,
            "fpr": false_positives / len(holdout),
            "tpr": true_positives / len(forget),
        })
    return results
