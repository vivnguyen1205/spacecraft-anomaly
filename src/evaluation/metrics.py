"""Event-level evaluation for anomaly detectors.

A detector outputs one boolean flag per time step. The labels describe
anomalies as inclusive (start, end) ranges. To compare the two fairly, flags
are first grouped into events (runs of consecutive flags), then predicted
events are matched against labelled events to count true positives, false
positives and false negatives.
"""

import numpy as np


def flags_to_events(flags: np.ndarray) -> list[tuple[int, int]]:
    """Merge runs of consecutive True flags into inclusive (start, end) ranges.

    Args:
        flags: 1-D boolean array, one entry per time step
            (e.g. np.abs(z) > k from the baseline).

    Returns:
        List of (start, end) index pairs, inclusive on both ends to match
        the label format, in time order. Empty list if nothing is flagged.

    Example:
        >>> flags_to_events(np.array([False, True, True, False, True]))
        [(1, 2), (4, 4)]
    """
    events = []
    inside = False
    start = 0
    for i, flag in enumerate(flags):
        if flag and not inside:
            start = i
            inside = True
        elif not flag and inside:
            inside = False
            events.append((start, i-1))
    if inside:
        events.append((start, len(flags)-1))
    return events


def overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
    """True if two inclusive (start, end) ranges share at least one time step.

    Example:
        >>> overlaps((1, 3), (3, 5))   # share step 3
        True
        >>> overlaps((1, 3), (4, 5))   # 3 and 4 are neighbours, not shared
        False
    """
    return a[0] <= b[1] and b[0] <= a[1]



def match_events(
    pred: list[tuple[int, int]], labels: list[tuple[int, int]]
) -> dict[str, int]:
    """Count true positives, false positives and false negatives at event level.

    - TP: a labelled event overlapped by at least one predicted event.
    - FN: a labelled event overlapped by no predicted event.
    - FP: a predicted event that overlaps no labelled event.

    TP and FN are counted over labels; FP over predictions. So 10 predictions
    inside one anomaly still count as 1 TP, and each stray alarm is 1 FP.

    Args:
        pred: predicted events, e.g. from flags_to_events.
        labels: labelled anomaly ranges for the same channel.

    Returns:
        {"tp": ..., "fp": ..., "fn": ...}

    Example:
        >>> match_events(pred=[(2, 3), (5, 6), (20, 21)],
        ...              labels=[(0, 10), (30, 40)])
        {'tp': 1, 'fp': 1, 'fn': 1}
    """
    tp = 0
    fn = 0
    # Loop 1, over labels: each labelled anomaly is either caught or missed.
    for label in labels:
        if any(overlaps(label, p) for p in pred):
            tp += 1
        else:
            fn += 1

    fp = 0
    # Loop 2, over predictions: an alarm that touches no label is a false alarm.
    for p in pred:
        if not any(overlaps(p, label) for label in labels):
            fp += 1

    return {"tp": tp, "fp": fp, "fn": fn}


def prf1(tp: int, fp: int, fn: int) -> dict[str, float]:
    """Precision, recall and F1 from event counts.

    - precision = tp / (tp + fp): when it alarms, how often is it real?
    - recall    = tp / (tp + fn): of the real anomalies, how many were caught?
    - f1        = 2 * p * r / (p + r): harmonic mean, high only if BOTH are high.

    When a denominator is 0 (e.g. no predictions at all, so tp + fp == 0),
    that score is defined as 0.0 instead of raising ZeroDivisionError.

    Args:
        tp, fp, fn: counts from match_events (or summed across channels).

    Returns:
        {"precision": ..., "recall": ..., "f1": ...}

    Example:
        >>> prf1(tp=3, fp=35, fn=0)   # P-1 baseline, window=100, k=3
        {'precision': 0.0789..., 'recall': 1.0, 'f1': 0.1463...}
    """
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"precision": precision,  "recall": recall,  "f1": f1}


def point_counts(
    flags: np.ndarray, labels: list[tuple[int, int]], adjust: bool = False
) -> dict[str, int]:
    """Count TP / FP / FN per time step, optionally with point adjustment.

    Point-wise scoring treats every time step as its own yes/no prediction:
    a flagged step inside a labelled range is a TP, a flagged step outside
    every range is an FP, and an unflagged step inside a range is an FN.

    Point adjustment (adjust=True) is a common but inflating convention:
    if ANY step inside a labelled range is flagged, EVERY step in that range
    counts as flagged. One lucky flag inside a 3,000-step anomaly turns into
    3,000 true positives. It's implemented here to show how much it flatters
    a detector, not to report it as the main score.

    Args:
        flags: 1-D boolean array, one entry per time step.
        labels: labelled anomaly ranges, inclusive (start, end).
        adjust: apply point adjustment before counting.

    Returns:
        {"tp": ..., "fp": ..., "fn": ...}, counted in time steps.
    """
    # Ground truth per step: True inside any labelled range (inclusive ends).
    truth = np.zeros(len(flags), dtype=bool)
    for start, end in labels:
        truth[start:end + 1] = True

    pred = flags.astype(bool).copy()   # copy so the caller's flags aren't modified
    if adjust:
        for start, end in labels:
            if pred[start:end + 1].any():
                pred[start:end + 1] = True

    return {
        "tp": int((pred & truth).sum()),
        "fp": int((pred & ~truth).sum()),
        "fn": int((~pred & truth).sum()),
    }
