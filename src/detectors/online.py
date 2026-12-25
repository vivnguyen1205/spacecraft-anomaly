"""Online (streaming) LSTM detector: one point at a time (Phase 5.4).

Offline (notebook 04) we had the whole test file and computed every error
at once. Live, points arrive one by one, so each channel keeps a small memory:
  - the last WINDOW values  -> input for the next prediction
  - the last SMOOTH errors  -> the smoothed error
and updates it on every point. Fed the same data, it must raise exactly the
same alarms as the offline version. Notebook 05 checks that.

No Redis in this file, so it can be tested on its own.
"""

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from src.detectors.lstm import LSTMForecaster, make_windows, predict, smooth

ROOT = Path(__file__).resolve().parents[2]
WINDOW = 250   # values the model looks at
SMOOTH = 30    # errors averaged
K = 3          # threshold = mean + K * std of the smoothed validation error


@dataclass
class StepResult:
    """What the detector worked out for one point."""

    step: int
    value: float
    prediction: float
    error: float
    smoothed: float
    in_alarm: bool
    event: dict | None = None   # set when an alarm STARTS or ENDS at this step


class ChannelDetector:
    """Streaming detector for one channel."""

    def __init__(self, chan: str, model: LSTMForecaster, threshold: float, history: np.ndarray) -> None:
        """
        Args:
            chan: channel id, e.g. "P-1".
            model: trained LSTMForecaster for this channel.
            threshold: alarm level for the smoothed error.
            history: the most recent values before the stream starts (the end of the
                train data), so the very first streamed point already has 250 values
                behind it. Same idea as the "history trick" in notebook 04.
        """
        self.chan = chan
        self.model = model
        self.threshold = threshold
        self.window: deque[float] = deque(history[-WINDOW:], maxlen=WINDOW)   # oldest drops off automatically
        self.errors: deque[float] = deque(maxlen=SMOOTH)
        self.in_alarm = False
        self.alarm_start: int | None = None

    def update(self, step: int, value: float) -> StepResult:
        """Handle one new point. Same as a batch of one."""
        return self.update_batch([step], [value])[0]

    def update_batch(self, steps: list[int], values: list[float]) -> list[StepResult]:
        """Handle several consecutive points of this channel with ONE model call (Phase 5.5).

        Point k is predicted from the WINDOW values just before it. Those are the
        stored window plus points 0..k-1 of this batch, all of which have arrived,
        so every window can be built up front and predicted together. Predictions
        are identical to doing it one point at a time; it's just one forward pass
        instead of len(values).
        """
        if not values:
            return []
        n = len(values)

        # 1. Predict every point in the batch at once.
        #    history = [stored 250 values][batch values]; point k's window is history[k : k + WINDOW]
        #    Its last value is history[k + WINDOW - 1]: the point right BEFORE point k (never point k itself).
        history = np.concatenate([np.array(self.window), np.asarray(values, dtype=float)])
        windows = np.lib.stride_tricks.sliding_window_view(history, WINDOW)[:n]   # shape (n, WINDOW), no copying
        predictions = predict(self.model, windows)

        # 2. Errors, smoothing and alarms stay one point at a time (they're cheap, and order matters).
        results = [self._score(step, float(value), float(pred)) for step, value, pred in zip(steps, values, predictions)]

        # 3. Only now remember the batch's values for the next predictions.
        self.window.extend(values)
        return results

    def _score(self, step: int, value: float, prediction: float) -> StepResult:
        """Error, smoothed error and alarm state for one point whose prediction is known."""
        error = abs(prediction - value)
        self.errors.append(error)          # deque(maxlen=SMOOTH): the oldest error drops off
        smoothed = float(np.mean(self.errors))

        # --- Alarm state: like flags_to_events, but one step at a time ---
        flagged = smoothed > self.threshold
        event = None
        if flagged and not self.in_alarm:              # alarm starts
            self.in_alarm, self.alarm_start = True, step
            event = {"chan": self.chan, "type": "start", "start": step}
        elif not flagged and self.in_alarm:            # alarm ends: the LAST flagged step was step - 1
            event = {"chan": self.chan, "type": "end", "start": self.alarm_start, "end": step - 1}
            self.in_alarm, self.alarm_start = False, None

        return StepResult(step, value, prediction, error, smoothed, self.in_alarm, event)


def build_detector(chan: str) -> ChannelDetector:
    """Load a channel's trained model and work out its threshold from validation data.

    The threshold is computed here from the same model the detector uses, with
    the same split as train_model (last 20% of train windows), so the streaming
    and offline versions are guaranteed to agree.
    """
    model = LSTMForecaster()
    model.load_state_dict(torch.load(ROOT / "models" / f"{chan}.pt"))
    model.eval()

    train_values = np.load(ROOT / "data" / "train" / f"{chan}.npy")[:, 0]
    X, y = make_windows(train_values, WINDOW)
    n_val = max(1, int(0.2 * len(X)))
    err_val = np.abs(predict(model, X[-n_val:]) - y[-n_val:])
    smooth_val = smooth(err_val, SMOOTH)
    threshold = float(smooth_val.mean() + K * smooth_val.std())

    return ChannelDetector(chan, model, threshold, history=train_values)
