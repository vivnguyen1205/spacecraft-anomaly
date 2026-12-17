"""Train one LSTM per channel and save its prediction errors (Phase 4.7).

This is the slow part (hours), so it runs as a script, not a notebook cell:
- Each channel is saved as soon as it finishes. If the run stops (crash,
  laptop asleep, Ctrl+C), running it again skips the finished channels.
- It saves the raw errors, not alarms. Smoothing and the threshold are
  cheap, so the notebook can change SMOOTH and K later without retraining.

Run from the project root:
    caffeinate -i python -m scripts.train_all_lstm                         # all 81 channels
    python -m scripts.train_all_lstm --channels P-1 D-12 --max-epochs 2    # quick test

Outputs:
    models/<chan>.pt          trained weights
    results/lstm/<chan>.npz   errors on validation and test data, plus training info
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.detectors.lstm import make_windows, predict, train_model

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
RESULTS = ROOT / "results" / "lstm"
WINDOW = 250


def run_channel(chan: str, max_epochs: int, patience: int) -> dict:
    """Train on one channel's train data, then compute errors on its val and test data."""
    train_values = np.load(DATA / "train" / f"{chan}.npy")[:, 0]
    test_values = np.load(DATA / "test" / f"{chan}.npy")[:, 0]

    X, y = make_windows(train_values, WINDOW)
    model, info = train_model(X, y, max_epochs=max_epochs, patience=patience)

    # Validation errors: normal data the model didn't learn from -> used for the threshold
    n_val = info["n_val"]
    err_val = np.abs(predict(model, X[-n_val:]) - y[-n_val:])
    naive_val = float(np.mean((X[-n_val:, -1] - y[-n_val:]) ** 2))

    # Test errors: put the last WINDOW train values in front, so every test step gets a guess
    X_test, y_test = make_windows(np.concatenate([train_values[-WINDOW:], test_values]), WINDOW)
    pred_test = predict(model, X_test)
    err_test = np.abs(pred_test - y_test)
    assert len(err_test) == len(test_values)

    torch.save(model.state_dict(), MODELS / f"{chan}.pt")
    np.savez(
        RESULTS / f"{chan}.npz",
        err_val=err_val,
        err_test=err_test,
        pred_test=pred_test,
        naive_val=naive_val,
        **info,
    )
    return info | {"naive_val": naive_val}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--channels", nargs="*", help="only these channels (default: all labelled channels)")
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    args = parser.parse_args()

    MODELS.mkdir(exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    labels = pd.read_csv(DATA / "labeled_anomalies.csv").drop_duplicates(subset="chan_id")
    channels = args.channels or labels["chan_id"].tolist()
    todo = [c for c in channels if not (RESULTS / f"{c}.npz").exists()]
    print(f"{len(channels)} channels, {len(channels) - len(todo)} already done, {len(todo)} to train", flush=True)

    start = time.time()
    for i, chan in enumerate(todo, 1):
        info = run_channel(chan, args.max_epochs, args.patience)
        elapsed = time.time() - start
        eta_min = elapsed / i * (len(todo) - i) / 60
        print(
            f"[{i}/{len(todo)}] {chan:6s} | epochs {info['epochs_run']:2d} (best {info['best_epoch']:2d})"
            f" | val {info['best_val']:.5f} vs naive {info['naive_val']:.5f}"
            f" | {info['seconds'] / 60:.1f} min | about {eta_min:.0f} min left",
            flush=True,
        )
    print(f"done in {(time.time() - start) / 3600:.1f} h", flush=True)


if __name__ == "__main__":
    main()
