"""LSTM forecasting detector.

Idea: train a model on a channel's normal (train) data to predict the next
value from a window of past values. On test data, a large gap between the
prediction and the actual value means the signal did something the model
didn't expect: a candidate anomaly.

This file grows step by step through Phase 4. Step 4.1: windowing.
"""

import numpy as np


def make_windows(values: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Turn one time series into (past window -> next value) training examples.

    Example i uses values[i : i + window] as input and values[i + window]
    as the target, so the model only ever sees the PAST when predicting.

    Args:
        values: 1-D array of telemetry values, length N.
        window: how many past values the model sees (L).

    Returns:
        X: shape (N - window, window): one row per example.
        y: shape (N - window,): the value right after each row of X.

    Example:
        >>> X, y = make_windows(np.array([10, 11, 12, 13, 14, 15]), window=3)
        >>> X
        array([[10, 11, 12],
               [11, 12, 13],
               [12, 13, 14]])
        >>> y
        array([13, 14, 15])
    """
    if len(values) <= window:
        raise ValueError(f"need more than {window} values, got {len(values)}")

    X_list = []
    y_list = []
    for i in range(len(values) - window):
        X_list.append(values[i:i+window])
        y_list.append(values[i+window])

    return np.array(X_list), np.array(y_list)

