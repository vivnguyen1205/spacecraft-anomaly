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
    # Plan (loop version):
    #   keep track of whether you're currently inside an event, and where it started
    #   for each index i and flag:
    #       flag is True and you're NOT inside an event  -> an event starts at i
    #       flag is False and you ARE inside an event    -> the event ended at i - 1
    #   after the loop: if you're still inside an event, it ends at the last index
    #
    # Edge cases to test: starts at index 0, ends on the last index,
    # all False, all True, a single-step event.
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
