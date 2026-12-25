"""Monitor: is the detector keeping up with the stream? (Phase 5.5)

Prints once a second:
    stream length   entries in the stream
    lag             entries the group hasn't been given yet (the backlog)
    pending         given to a consumer but not acked yet (being worked on)
    in / out        entries per second arriving / being read by the group

If "lag" keeps growing, the detector is slower than the data: that's backpressure.

Run from the project root:
    python -m services.monitor.lag
"""

import argparse
import time

import redis


def group_info(r: redis.Redis, stream: str, group: str) -> dict | None:
    """The consumer group's entry from XINFO GROUPS, or None if it doesn't exist yet."""
    try:
        groups = r.xinfo_groups(stream)
    except redis.ResponseError:   # stream doesn't exist yet
        return None
    return next((g for g in groups if g["name"] == group), None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stream", default="telemetry")
    parser.add_argument("--group", default="detectors")
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--redis-url", default="redis://localhost:6379")
    args = parser.parse_args()

    r = redis.Redis.from_url(args.redis_url, decode_responses=True)
    prev_len, prev_read, prev_t = None, None, None
    print(f"{'time':>5} | {'stream':>7} | {'lag':>6} | {'pending':>7} | {'in/s':>6} | {'out/s':>6}")

    start = time.monotonic()
    try:
        while True:
            now = time.monotonic()
            length = r.xlen(args.stream)
            info = group_info(r, args.stream, args.group)
            lag = info.get("lag") if info else None              # Redis 7+: entries not yet delivered
            pending = info["pending"] if info else 0
            read = info.get("entries-read") or 0 if info else 0  # total entries delivered to the group

            if prev_t is not None:
                dt = now - prev_t
                rate_in = (length - prev_len) / dt
                rate_out = (read - prev_read) / dt
                print(
                    f"{now - start:5.0f} | {length:7d} | {lag if lag is not None else '-':>6} | {pending:7d}"
                    f" | {rate_in:6.0f} | {rate_out:6.0f}",
                    flush=True,
                )
            prev_len, prev_read, prev_t = length, read, now
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
