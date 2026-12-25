"""Consumer: reads the telemetry stream through a consumer group (Phase 5.3).

Redis remembers, per group, which entries were delivered and which were
acknowledged (XACK). So a consumer that crashes can restart and:
  1. first re-read its PENDING entries (delivered to it, never acked), then
  2. carry on with NEW entries.
Nothing is lost. An entry being handled at the moment of the crash is handled
again after the restart ("at-least-once" delivery).

For now "handling" an entry just counts it. In 5.4 this becomes the detector.

Run from the project root (Redis up, replayer sending or already sent):
    python -m services.consumer.consumer
    python -m services.consumer.consumer --crash-after 50     # simulate a crash
"""

import argparse
import os
from typing import Callable

import redis

SEEN = "seen:{group}"   # hash: "<chan>:<step>" -> times handled. Lets us PROVE nothing was lost or doubled.


def ensure_group(r: redis.Redis, stream: str, group: str) -> None:
    """Create the consumer group if it doesn't exist yet.

    id="0": a new group starts from the beginning of the stream.
    mkstream=True: also create the stream if the replayer hasn't run yet.
    """
    try:
        r.xgroup_create(stream, group, id="0", mkstream=True)
        print(f"created group '{group}'")
    except redis.ResponseError as err:
        if "BUSYGROUP" not in str(err):   # BUSYGROUP = "already exists", which is fine
            raise


def handle(r: redis.Redis, group: str, fields: dict[str, str]) -> None:
    """Handle one telemetry point. For now: record that it was seen."""
    r.hincrby(SEEN.format(group=group), f"{fields['chan']}:{fields['step']}", 1)


def consume(
    r: redis.Redis,
    stream: str,
    group: str,
    consumer: str,
    crash_after: int | None = None,
    idle_exit: float | None = None,
    handler: Callable[[dict[str, str]], None] | None = None,
    batch_handler: Callable[[list[dict[str, str]]], None] | None = None,
    count: int = 10,
) -> int:
    """Read, handle and acknowledge entries until there's nothing new for idle_exit seconds.

    handler: called with each entry's fields. Default: just record that it was seen.
    The detector service (5.4) passes its own handler and reuses this loop.
    batch_handler: called ONCE per read with every entry's fields (5.5 batching).
        All of them are acked together afterwards, so a crash mid-batch leaves the
        whole batch pending and it's handled again on restart.
    count: the most entries to read at once. Bigger = fewer round trips and bigger
        batches, but more entries to redo after a crash.
    """
    read_from = "0"   # start with MY pending entries (left over from a crash); switch to ">" when done
    handled = 0

    while True:
        # Read up to 10 entries through the group. Redis tracks the group's position.
        # block=1000: wait up to 1 s for new data (only matters for ">")
        response = r.xreadgroup(group, consumer, {stream: read_from}, count=count, block=1000)

        entries = response[0][1] if response else []
        if not entries:
            if read_from == "0":
                print("no pending entries left: switching to new ones")
                read_from = ">"
                continue
            if idle_exit is not None:
                idle_exit -= 1
                if idle_exit <= 0:
                    return handled
            continue

        if batch_handler is not None:
            batch_handler([fields for _, fields in entries])
            r.xack(stream, group, *[entry_id for entry_id, _ in entries])   # one XACK for the whole batch
            handled += len(entries)
            continue

        for entry_id, fields in entries:
            if handler is not None:
                handler(fields)
            else:
                handle(r, group, fields)
            handled += 1

            if crash_after is not None and handled >= crash_after:
                print(f"CRASH after handling {handled} entries (last {entry_id} was handled but NOT acked)", flush=True)  # flush: _exit skips printing buffered output
                os._exit(1)   # die immediately, like a real crash: no cleanup, no ack

            # Acknowledge only AFTER handling: a crash before this line means the entry
            # stays pending and is handled again on restart (at-least-once).
            r.xack(stream, group, entry_id)

        if handled % 50 < len(entries):
            print(f"handled {handled} | last {entries[-1][0]}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stream", default="telemetry")
    parser.add_argument("--group", default="detectors")
    parser.add_argument("--consumer", default="consumer-1", help="this consumer's name within the group")
    parser.add_argument("--crash-after", type=int, help="simulate a crash after handling this many entries")
    parser.add_argument("--idle-exit", type=float, default=5, help="stop after this many seconds with no new data")
    parser.add_argument("--redis-url", default="redis://localhost:6379")
    args = parser.parse_args()

    r = redis.Redis.from_url(args.redis_url, decode_responses=True)
    ensure_group(r, args.stream, args.group)
    handled = consume(r, args.stream, args.group, args.consumer, args.crash_after, args.idle_exit)

    seen = r.hgetall(SEEN.format(group=args.group))
    pending = r.xpending(args.stream, args.group)["pending"]
    doubles = {k: v for k, v in seen.items() if int(v) > 1}
    print(f"\nthis run handled {handled}")
    print(f"stream length {r.xlen(args.stream)} | unique points ever handled {len(seen)} | still pending {pending}")
    print(f"handled more than once: {doubles or 'none'}")


if __name__ == "__main__":
    main()
