"""Detector service: streaming LSTM anomaly detection (Phase 5.4).

Reads telemetry through the consumer group (the 5.3 loop, with acks and
crash recovery) and runs each point through that channel's ChannelDetector.
Alarms are saved to Redis.

Run from the project root (Redis up):
    python -m services.detector.detector
    python -m services.replayer.replayer --channels P-1 --rate 200 --reset   # in another terminal

Alarms are stored in the hash "anomalies", keyed "<chan>:<start step>".
Writing by key is idempotent: if an entry is redelivered after a crash, the
same key is overwritten with the same data instead of adding a duplicate.
"""

import argparse
import json
import time

import redis

from services.consumer.consumer import consume, ensure_group
from src.detectors.online import ChannelDetector, build_detector

ANOMALIES = "anomalies"


class DetectorService:
    """Routes each stream entry to its channel's detector and records alarms."""

    def __init__(self, r: redis.Redis) -> None:
        self.r = r
        self.detectors: dict[str, ChannelDetector] = {}
        self.last_step: dict[str, int] = {}   # per channel, to skip redelivered points
        self.handled = 0
        self.skipped = 0
        self.started = time.monotonic()

    def detector_for(self, chan: str) -> ChannelDetector:
        """Load a channel's model the first time one of its points arrives."""
        if chan not in self.detectors:
            self.detectors[chan] = build_detector(chan)
            print(f"loaded {chan} | threshold {self.detectors[chan].threshold:.4f}", flush=True)
        return self.detectors[chan]

    def handle(self, fields: dict[str, str]) -> None:
        """Handle one stream entry."""
        chan, step, value = fields["chan"], int(fields["step"]), float(fields["value"])

        # A redelivered point (at-least-once) must not be fed in twice: it would put a
        # duplicate value into the 250-value window and shift every later prediction.
        if step <= self.last_step.get(chan, -1):
            self.skipped += 1
            return
        self.last_step[chan] = step

        result = self.detector_for(chan).update(step, value)
        self.handled += 1

        if result.event is not None:
            event = result.event
            key = f"{chan}:{event['start']}"
            self.r.hset(ANOMALIES, key, json.dumps(event))   # same key on redelivery -> no duplicates
            print(f"ALARM {event['type']:5s} {chan} | {event}", flush=True)

        if self.handled % 500 == 0:
            rate = self.handled / (time.monotonic() - self.started)
            print(f"handled {self.handled} | {rate:.0f} points/s | skipped {self.skipped}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stream", default="telemetry")
    parser.add_argument("--group", default="detectors")
    parser.add_argument("--consumer", default="detector-1")
    parser.add_argument("--idle-exit", type=float, help="stop after this many seconds with no new data (default: run forever)")
    parser.add_argument("--redis-url", default="redis://localhost:6379")
    args = parser.parse_args()

    r = redis.Redis.from_url(args.redis_url, decode_responses=True)
    ensure_group(r, args.stream, args.group)
    service = DetectorService(r)
    print(f"detector listening on '{args.stream}' as {args.group}/{args.consumer}", flush=True)

    try:
        consume(r, args.stream, args.group, args.consumer, idle_exit=args.idle_exit, handler=service.handle)
    except KeyboardInterrupt:
        print("\nstopped (Ctrl+C)")
    print(f"handled {service.handled} | skipped {service.skipped} | alarms stored: {r.hlen(ANOMALIES)}")


if __name__ == "__main__":
    main()
