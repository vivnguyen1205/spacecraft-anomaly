"""LSTM forecasting detector.

Idea: train a model on a channel's normal (train) data to predict the next
value from a window of past values. On test data, a large gap between the
prediction and the actual value means the signal did something the model
didn't expect: a candidate anomaly.

This file grows step by step through Phase 4.
  4.1 make_windows: time series -> (window, next value) examples
  4.3 LSTMForecaster: the model
  4.5 predict: run a trained model over many windows
"""

import numpy as np
import torch
from torch import nn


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


class LSTMForecaster(nn.Module):
    """Predict the next telemetry value from a window of past values.

    Architecture (similar to the NASA paper's: 2 LSTM layers of 80 units):
        input window (batch, window, 1)
          -> LSTM, 2 stacked layers   -> a hidden state at every step (batch, window, hidden)
          -> keep only the LAST step  -> (batch, hidden): a summary of the whole window
          -> Linear layer             -> (batch, 1): the predicted next value

    Args:
        n_features: numbers per time step (1 = telemetry value only).
        hidden_size: size of the LSTM's memory vector at each step.
        num_layers: how many LSTM layers are stacked.
        dropout: fraction of connections randomly switched off between LSTM
            layers during training, to reduce overfitting.
    """

    def __init__(
        self,
        n_features: int = 1,
        hidden_size: int = 80,
        num_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()   # required first line in every nn.Module: sets up PyTorch's bookkeeping
        self.lstm = nn.LSTM(
            input_size=n_features,      # how many numbers arrive at each time step?
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            batch_first=True,     # our tensors are (batch, steps, features), not (steps, batch, features)
        )
        self.head = nn.Linear(hidden_size, 1)   # in: layer 2's last note (80 numbers), out: one predicted value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, window, n_features) -> predictions: (batch, 1)."""
        # Step 1: read the whole window. `output` is the memory after EVERY step:
        #         (batch, window, hidden_size). The second return value, (h_n, c_n),
        #         is the final memory per layer; it isn't needed here, so `_` discards it.
        output, _ = self.lstm(x)

        # Step 2: keep only the memory after the LAST step, a summary of the window.
        #         [:, -1, :] = every window in the batch, last time step, all hidden units.
        last = output[:, -1, :]          # (batch, hidden_size)

        # Step 3: turn that summary into one number, the predicted next value.
        return self.head(last)           # (batch, 1)


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
    """Run a trained model over many windows and return every prediction.

    Like evaluate() in the notebook, but it keeps the guesses instead of
    averaging a loss, so they can be plotted and compared with the real values.

    Args:
        model: a trained LSTMForecaster.
        X: windows from make_windows, shape (n, window).
        batch_size: windows per forward pass. Bigger is faster but uses more
            memory; the result is the same either way.

    Returns:
        Predictions, shape (n,): one guess per window, for the value right after it.
    """
    model.eval()                                   # dropout OFF: use every note
    X_t = torch.tensor(X, dtype=torch.float32).unsqueeze(-1)   # (n, window, 1)
    preds = [model(X_t[i:i + batch_size]) for i in range(0, len(X_t), batch_size)]
    return torch.cat(preds).squeeze(-1).numpy()   # (n, 1) -> (n,)

