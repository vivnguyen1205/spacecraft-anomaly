"""Detector service: streaming LSTM anomaly detection (Phase 5.4; batched in 5.5; stored in 6.2).

Reads telemetry through the consumer group (the 5.3 loop, with acks and
crash recovery), runs each point through that channel's ChannelDetector,
and writes every scored point and alarm to TimescaleDB.

Run from the project root (Redis and TimescaleDB up: `docker compose up -d`):
    python -m services.detector.detector
    python -m services.replayer.replayer --channels P-1 --rate 200 --reset   # in another terminal

Order per batch: predict -> write to the database -> COMMIT -> XACK in Redis.
The data is safe in the database before Redis is told the batch is done, so
a crash (or a database outage) at any point leaves the batch pending, and it's
redone on restart. Every write is idempotent, so redoing it is harmless.
"""

import argparse
import time
from datetime import datetime, timezone

import redis

from services.consumer.consumer import consume, ensure_group
from src.detectors.online import ChannelDetector, build_detector
from src.storage.db import connect, init_schema
from src.storage.writer import AlarmEnd, AlarmStart, PointRow, write_batch


def to_time(ts: str) -> datetime:
    """The replayer's send time (seconds since 1970, as text) -> a timezone-aware datetime."""
    return datetime.fromtimestamp(float(ts), tz=timezone.utc)


class DetectorService:
    """Routes each stream entry to its channel's detector and stores the results."""

    def __init__(self, conn) -> None:
        self.conn = conn
        self.detectors: dict[str, ChannelDetector] = {}
        self.last_step: dict[str, int] = {}          # per channel, to skip redelivered points
        self.prev_time: dict[str, datetime] = {}     # per channel: time of the previous point (an alarm's end time)
        self.alarm_start_time: dict[str, datetime] = {}   # per channel: when its open alarm started
        self.handled = 0
        self.skipped = 0
        self.started = time.monotonic()

    def detector_for(self, chan: str) -> ChannelDetector:
        """Load a channel's model the first time one of its points arrives."""
        if chan not in self.detectors:
            self.detectors[chan] = build_detector(chan)
            print(f"loaded {chan} | threshold {self.detectors[chan].threshold:.4f}", flush=True)
        return self.detectors[chan]

    def handle_batch(self, entries: list[dict[str, str]]) -> None:
        """Handle every entry from one read: group by channel, one model call per channel, one DB write."""
        by_chan: dict[str, list[tuple[int, float, datetime, str]]] = {}
        for fields in entries:
            chan, step = fields["chan"], int(fields["step"])
            # A redelivered point (at-least-once) must not be fed in twice: it would put a
            # duplicate value into the 250-value window and shift every later prediction.
            if step <= self.last_step.get(chan, -1):
                self.skipped += 1
                continue
            self.last_step[chan] = step
            by_chan.setdefault(chan, []).append(
                (step, float(fields["value"]), to_time(fields["ts"]), fields.get("cmds", ""))
            )

        points: list[PointRow] = []
        alarms: list[AlarmStart | AlarmEnd] = []
        for chan, batch in by_chan.items():
            det = self.detector_for(chan)
            steps = [step for step, _, _, _ in batch]
            values = [value for _, value, _, _ in batch]
            for (step, value, t, cmds), result in zip(batch, det.update_batch(steps, values)):
                points.append(PointRow(t, chan, step, value, result.prediction, result.error,
                                       result.smoothed, det.threshold, result.in_alarm, cmds))
                if result.event is not None:
                    alarms.append(self.to_alarm(chan, result.event, t))
                self.prev_time[chan] = t

        write_batch(self.conn, points, alarms)   # raises on failure -> no ack -> batch redone after restart

        before = self.handled
        self.handled += len(points)
        if self.handled // 1000 > before // 1000:   # progress every 1,000 points
            rate = self.handled / (time.monotonic() - self.started)
            print(f"handled {self.handled} | {rate:.0f} points/s | skipped {self.skipped}", flush=True)

    def to_alarm(self, chan: str, event: dict, t: datetime) -> AlarmStart | AlarmEnd:
        """Turn a detector event into a row for the anomalies table."""
        print(f"ALARM {event['type']:5s} {chan} | {event}", flush=True)
        if event["type"] == "start":
            self.alarm_start_time[chan] = t
            return AlarmStart(chan, event["start"], t)
        # An end event arrives at the first step BELOW the threshold, so the alarm's last
        # step is the previous one, and so is its end time.
        start_time = self.alarm_start_time.pop(chan, self.prev_time[chan])
        return AlarmEnd(chan, event["start"], start_time, event["end"], self.prev_time[chan])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stream", default="telemetry")
    parser.add_argument("--group", default="detectors")
    parser.add_argument("--consumer", default="detector-1")
    parser.add_argument("--batch", type=int, default=100, help="most entries read and predicted at once")
    parser.add_argument("--idle-exit", type=float, help="stop after this many seconds with no new data (default: run forever)")
    parser.add_argument("--redis-url", default="redis://localhost:6379")
    args = parser.parse_args()

    r = redis.Redis.from_url(args.redis_url, decode_responses=True)
    ensure_group(r, args.stream, args.group)
    conn = connect()
    init_schema(conn)
    service = DetectorService(conn)
    print(f"detector listening on '{args.stream}' as {args.group}/{args.consumer}, writing to TimescaleDB", flush=True)

    try:
        consume(
            r, args.stream, args.group, args.consumer,
            idle_exit=args.idle_exit, batch_handler=service.handle_batch, count=args.batch,
        )
    except KeyboardInterrupt:
        print("\nstopped (Ctrl+C)")
    finally:
        conn.close()
    print(f"handled {service.handled} | skipped {service.skipped}")


if __name__ == "__main__":
    main()
