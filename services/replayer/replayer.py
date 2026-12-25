"""Replayer: a "fake spacecraft" that streams test telemetry into Redis (Phase 5.2).

It reads one or more channels' test files and sends one point per channel
every 1/rate seconds to a Redis Stream, as if the data were arriving live.

Each stream entry looks like:
    {"chan": "P-1", "step": "42", "value": "-0.6951619", "cmds": "3,7", "ts": "1798235556.07"}
`cmds` lists the command flags (columns 1+ of the .npy file) that are on at
that step. It's empty most of the time. The LLM explainer will use it later.

Run from the project root (Redis must be up: `docker compose up -d`):
    python -m services.replayer.replayer --channels P-1 --rate 10
    python -m services.replayer.replayer --channels P-1 S-1 --rate 50 --limit 500 --reset
"""

import argparse
import time
from pathlib import Path

import numpy as np
import redis

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "test"


def load_channel(chan: str) -> np.ndarray:
    """A channel's test data: shape (steps, 1 + n_commands). Column 0 is the value."""
    return np.load(DATA / f"{chan}.npy")


def to_entry(chan: str, step: int, row: np.ndarray, ts: float) -> dict[str, str]:
    """One stream entry. Redis stores text, so every field becomes a string.

    ts is the send time (seconds since 1970). It travels with the point, so a point
    redelivered after a crash keeps its original time: the database uses
    (chan, step, time) to recognise it as a duplicate (Phase 6).
    """
    active = np.flatnonzero(row[1:])   # indices of the command flags that are on
    return {
        "chan": chan,
        "step": str(step),
        "value": repr(float(row[0])),   # repr keeps full float precision
        "cmds": ",".join(map(str, active)),
        "ts": repr(ts),
    }


def replay(
    r: redis.Redis,
    stream: str,
    channels: dict[str, np.ndarray],
    rate: float,
    limit: int | None = None,
) -> int:
    """Send every channel's points to the stream, `rate` steps per second.

    At each step, one point per channel is sent. Steps are scheduled at
    start + step / rate, so the rate stays steady even if sending is slow.

    Returns:
        The number of entries sent.
    """
    n_steps = max(len(data) for data in channels.values())
    if limit is not None:
        n_steps = min(n_steps, limit)
    interval = 1.0 / rate
    start = time.monotonic()   # a clock that only moves forward (unaffected by clock changes)
    sent = 0

    for step in range(n_steps):
        # Wait until this step's scheduled time. Sleeping "whatever's left" (not a fixed
        # interval) means slow sends don't add up into drift.
        delay = start + step * interval - time.monotonic()
        if delay > 0:   # running late? don't sleep: catch up
            time.sleep(delay)

        for chan, data in channels.items():
            if step < len(data):   # channels have different lengths; a short one just stops
                r.xadd(stream, to_entry(chan, step, data[step], time.time()))   # this step's row -> dict of strings
                sent += 1

        if step % int(rate * 10) == 0:   # progress roughly every 10 seconds
            lag = time.monotonic() - (start + step * interval)
            print(f"step {step}/{n_steps} | sent {sent} | behind schedule by {lag * 1000:.0f} ms", flush=True)

    return sent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--channels", nargs="+", default=["P-1"])
    parser.add_argument("--rate", type=float, default=10, help="steps per second (each step sends one point per channel)")
    parser.add_argument("--limit", type=int, help="stop after this many steps")
    parser.add_argument("--stream", default="telemetry")
    parser.add_argument("--reset", action="store_true", help="delete the stream first")
    parser.add_argument("--redis-url", default="redis://localhost:6379")
    args = parser.parse_args()

    r = redis.Redis.from_url(args.redis_url, decode_responses=True)
    r.ping()   # fail fast with a clear error if Redis isn't running
    if args.reset:
        r.delete(args.stream)

    channels = {chan: load_channel(chan) for chan in args.channels}
    print(f"replaying {list(channels)} at {args.rate:g} steps/s into '{args.stream}'", flush=True)

    start = time.monotonic()
    try:
        sent = replay(r, args.stream, channels, args.rate, args.limit)
    except KeyboardInterrupt:
        print("\nstopped (Ctrl+C)")
        return
    elapsed = time.monotonic() - start
    print(f"done: {sent} entries in {elapsed:.1f} s | stream length now {r.xlen(args.stream)}")


if __name__ == "__main__":
    main()
