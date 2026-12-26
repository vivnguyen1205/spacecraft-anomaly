"""Writing detector output to TimescaleDB (Phase 6.2).

Every write here is idempotent, because the detector has at-least-once delivery:
after a crash, a batch can be written a second time, and that must change nothing.
  - points:    the key (chan, step, time) + ON CONFLICT DO NOTHING -> a repeat is skipped
  - anomalies: the key (chan, start_time) + ON CONFLICT DO UPDATE  -> a repeat rewrites the same row
"""

from dataclasses import dataclass
from datetime import datetime

import psycopg

INSERT_POINTS = """
    INSERT INTO points (time, chan, step, value, prediction, error, smoothed, threshold, in_alarm, cmds)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    ON CONFLICT DO NOTHING
"""

# An alarm START creates the row (no end yet). Seen again? Leave it alone.
INSERT_ALARM_START = """
    INSERT INTO anomalies (chan, start_step, start_time)
    VALUES (%s, %s, %s)
    ON CONFLICT (chan, start_time) DO NOTHING
"""

# An alarm END fills in the end. Written as an upsert so it also works if the start row
# is missing (e.g. the alarm started before a restart): it creates the whole row instead.
UPSERT_ALARM_END = """
    INSERT INTO anomalies (chan, start_step, start_time, end_step, end_time)
    VALUES (%s, %s, %s, %s, %s)
    ON CONFLICT (chan, start_time) DO UPDATE
        SET end_step = EXCLUDED.end_step, end_time = EXCLUDED.end_time
"""


@dataclass
class PointRow:
    """One scored point, ready for the points table."""

    time: datetime
    chan: str
    step: int
    value: float
    prediction: float
    error: float
    smoothed: float
    threshold: float
    in_alarm: bool
    cmds: str = ""   # command flags on at this step, e.g. "3,7" ("" = none)

    def as_tuple(self) -> tuple:
        return (self.time, self.chan, self.step, self.value, self.prediction,
                self.error, self.smoothed, self.threshold, self.in_alarm, self.cmds)


@dataclass
class AlarmStart:
    chan: str
    start_step: int
    start_time: datetime


@dataclass
class AlarmEnd:
    chan: str
    start_step: int
    start_time: datetime
    end_step: int
    end_time: datetime


def write_batch(conn: psycopg.Connection, points: list[PointRow], alarms: list[AlarmStart | AlarmEnd]) -> None:
    """Write one batch of points and alarms in ONE transaction, then commit.

    One transaction = all or nothing: a crash halfway through saves none of the
    batch, and since it wasn't acked in Redis either, the whole batch is redone.
    Raises on any database error; the caller must then NOT ack the batch.
    """
    with conn.transaction():
        with conn.cursor() as cur:
            if points:
                cur.executemany(INSERT_POINTS, [p.as_tuple() for p in points])
            for alarm in alarms:   # alarms are rare: a few per channel, so one statement each is fine
                if isinstance(alarm, AlarmStart):
                    cur.execute(INSERT_ALARM_START, (alarm.chan, alarm.start_step, alarm.start_time))
                else:
                    cur.execute(UPSERT_ALARM_END, (alarm.chan, alarm.start_step, alarm.start_time,
                                                   alarm.end_step, alarm.end_time))
