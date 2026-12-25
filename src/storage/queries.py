"""Read queries for the dashboard (Phase 6.3). No Streamlit here, so they're testable alone."""

from datetime import datetime, timedelta

import pandas as pd
import psycopg

MAX_POINTS = 1500   # roughly a chart's width in pixels: more points than this can't be seen anyway


def channels(conn: psycopg.Connection) -> list[str]:
    """Channels that have data, alphabetically."""
    return [row[0] for row in conn.execute("SELECT DISTINCT chan FROM points ORDER BY chan")]


def latest(conn: psycopg.Connection, chan: str) -> dict | None:
    """The newest stored point for a channel, plus how many points it has."""
    row = conn.execute(
        """
        SELECT time, step, value, prediction, smoothed, threshold, in_alarm,
               (SELECT count(*) FROM points WHERE chan = %(chan)s) AS n_points
        FROM points WHERE chan = %(chan)s
        ORDER BY time DESC LIMIT 1
        """,
        {"chan": chan},
    ).fetchone()
    if row is None:
        return None
    keys = ["time", "step", "value", "prediction", "smoothed", "threshold", "in_alarm", "n_points"]
    return dict(zip(keys, row))


def series(conn: psycopg.Connection, chan: str, since: datetime, until: datetime) -> tuple[pd.DataFrame, float | None]:
    """Points for a channel in [since, until], downsampled if there are too many to draw.

    Returns:
        A DataFrame with columns time, value_min, value_max, value, prediction,
        smoothed, threshold, in_alarm (value_min == value_max when not downsampled),
        and the bucket size in seconds (None if not downsampled).
    """
    params = {"chan": chan, "since": since, "until": until}
    n, first, last = conn.execute(
        "SELECT count(*), min(time), max(time) FROM points WHERE chan = %(chan)s AND time BETWEEN %(since)s AND %(until)s",
        params,
    ).fetchone()

    if n <= MAX_POINTS:
        sql = """
            SELECT time, value AS value_min, value AS value_max, value, prediction,
                   smoothed, threshold, in_alarm
            FROM points
            WHERE chan = %(chan)s AND time BETWEEN %(since)s AND %(until)s
            ORDER BY time
        """
        bucket_s = None
    else:
        # Pick a bucket size that gives about MAX_POINTS buckets.
        # Size it from where the data actually is, not the window asked for: a 30-minute
        # window holding 2 minutes of data should still get ~MAX_POINTS buckets.
        bucket_s = max(0.001, (last - first).total_seconds() / MAX_POINTS)
        params["bucket"] = timedelta(seconds=bucket_s)
        # min/max for the value (a band, so spikes stay visible), max for the error (a short
        # spike above the threshold must not be averaged away), bool_or for the alarm flag.
        sql = """
            SELECT time_bucket(%(bucket)s, time) AS time,
                   min(value) AS value_min, max(value) AS value_max, avg(value) AS value,
                   avg(prediction) AS prediction, max(smoothed) AS smoothed,
                   max(threshold) AS threshold, bool_or(in_alarm) AS in_alarm
            FROM points
            WHERE chan = %(chan)s AND time BETWEEN %(since)s AND %(until)s
            GROUP BY 1 ORDER BY 1
        """
    cols = ["time", "value_min", "value_max", "value", "prediction", "smoothed", "threshold", "in_alarm"]
    df = pd.DataFrame(conn.execute(sql, params).fetchall(), columns=cols)
    return df, bucket_s


def alarms(conn: psycopg.Connection, chan: str | None = None) -> pd.DataFrame:
    """Alarms, newest first. end_time is empty while an alarm is still open."""
    # The f-string below only ever inserts one of two FIXED strings; the channel itself
    # still goes in as a %(chan)s placeholder, never into the SQL text.
    where, params = ("WHERE chan = %(chan)s", {"chan": chan}) if chan else ("", {})
    rows = conn.execute(
        f"""
        SELECT chan, start_step, end_step, start_time, end_time
        FROM anomalies {where}
        ORDER BY start_time DESC
        """,
        params,
    ).fetchall()
    return pd.DataFrame(rows, columns=["chan", "start_step", "end_step", "start_time", "end_time"])
