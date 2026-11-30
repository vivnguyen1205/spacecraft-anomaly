"""Baseline anomaly detector: rolling z-score.

For each time step, measure how far the value is from the mean of the
previous `window` values, in units of their standard deviation. Values with
|z| > k are treated as anomalous.

This is the simple reference point that later detectors (the LSTM) must beat.
"""

import numpy as np
import pandas as pd

# Smallest std allowed in the z-score denominator. Flat signals (e.g. A-1,
# constant at 1.0) have std = 0, which would give 0/0 = NaN or x/0 = inf.
DEFAULT_MIN_STD = 1e-8


def rolling_zscore(
    values: np.ndarray, window: int, min_std: float = DEFAULT_MIN_STD
) -> np.ndarray:
    """For each time step, how many standard deviations the value is from
    the mean of the previous `window` values.

    Uses only PAST values (causal), so it works the same on a live stream.

    Args:
        values: 1-D array of telemetry values.
        window: how many past values define "recent normal".
        min_std: floor for the std, so flat signals don't divide by zero.

    Returns:
        Array of z-scores, same length as `values`. The first `window` steps
        are NaN because there isn't a full window of history yet.

    Known limitation: right after a flat stretch the std is tiny, so even an
    ordinary change gets a huge z-score (false alarms). A floor based on the
    channel's train std would be more robust.
    """
    s = pd.Series(values)

    # Rolling mean/std over `window` values. Row i's window ends AT row i,
    # so it includes the current value...
    rolling_mean = s.rolling(window).mean()
    rolling_std = s.rolling(window).std()

    # ...so shift by 1: row i now uses rows i-window .. i-1 (only the past).
    # Otherwise a spike would be part of its own average and look less unusual.
    past_mean = rolling_mean.shift(1)
    past_std = rolling_std.shift(1)

    # clip (rather than replace(0, ...)) also catches near-zero stds like 1e-17
    # from floating-point rounding.
    past_std = past_std.clip(lower=min_std)

    z = (s - past_mean) / past_std
    return z.to_numpy()
