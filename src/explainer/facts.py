"""The fact builder: everything the LLM is allowed to say about an alarm (Phase 7.1).

"Code computes the facts, the LLM only writes them up." This file is the
"code computes" half. No LLM here: it reads the database and returns a plain
dict of numbers and labels. The LLM (7.2) gets ONLY this dict, and the
grounding check (7.3) checks the summary against it.

Which steps count as "during" the alarm?
    The alarm fires when the SMOOTHED error (mean of the last 30 errors) crosses
    the threshold, so it lags: the values that caused it can be up to 29 steps
    before start_step. So "during" starts at start_step - (SMOOTH - 1), and
    "before" is the CONTEXT_STEPS points just before that, i.e. what normal
    looked like.

Numbers are rounded to 4 decimals, because the LLM copies numbers from here
and the grounding check compares them as text.

Try it (TimescaleDB up, with a replay stored):
    python -m src.explainer.facts --chan S-1
"""

import argparse
import json
from collections import Counter
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import psycopg

from src.detectors.online import SMOOTH
from src.storage.db import connect

CONTEXT_STEPS = 250               # "normal" window before the alarm (= the model's input window)
NEARBY = timedelta(seconds=2)     # how close in time another channel's alarm must be to count as "at the same time"
# Evidence strength from how far the peak went above the threshold (peak / threshold).
# Judgement calls, not tuned: just above the line is "weak", several times over is "strong".
WEAK_BELOW, STRONG_FROM = 1.25, 2.0

DATA_NOTE = (
    "Values are anonymized and scaled to roughly -1..1. The physical quantity measured "
    "is unknown, and command numbers are anonymized indices, not named commands."
)


def rnd(x: float) -> float:
    """Round for the fact sheet (and turn numpy floats into plain floats for JSON)."""
    return round(float(x), 4)


def stats(values: np.ndarray) -> dict:
    """Mean, spread and range of some values."""
    return {
        "mean": rnd(values.mean()),
        "std": rnd(values.std()),
        "min": rnd(values.min()),
        "max": rnd(values.max()),
    }


def get_alarm(conn: psycopg.Connection, chan: str, start_time: datetime) -> dict:
    """One row of the anomalies table, as a dict. Raises if it doesn't exist or is still open."""
    row = conn.execute(
        "SELECT start_step, start_time, end_step, end_time FROM anomalies WHERE chan = %s AND start_time = %s",
        (chan, start_time),
    ).fetchone()
    if row is None:
        raise LookupError(f"no alarm for {chan} starting at {start_time}")
    alarm = dict(zip(["start_step", "start_time", "end_step", "end_time"], row))
    if alarm["end_step"] is None:
        raise ValueError(f"alarm {chan} @ {alarm['start_step']} is still open: explain it once it ends")
    return alarm


def get_points(conn: psycopg.Connection, chan: str, end_time: datetime, n: int) -> pd.DataFrame:
    """The last n points of a channel up to end_time, oldest first.

    Selected by TIME, not step: if a channel was replayed twice, the same step exists
    twice, and only the replay this alarm happened in is the right one.
    """
    rows = conn.execute(
        """
        SELECT step, value, prediction, error, smoothed, threshold, cmds
        FROM points WHERE chan = %s AND time <= %s
        ORDER BY time DESC LIMIT %s
        """,
        (chan, end_time, n),
    ).fetchall()
    df = pd.DataFrame(rows, columns=["step", "value", "prediction", "error", "smoothed", "threshold", "cmds"])
    return df.iloc[::-1].reset_index(drop=True)


def command_facts(cmds: pd.Series, steps: pd.Series) -> list[dict]:
    """Which commands were on, for how many steps, and the last step each was on."""
    counts: Counter[int] = Counter()
    last: dict[int, int] = {}
    for step, text in zip(steps, cmds):
        for c in filter(None, text.split(",")):   # "3,7" -> 3, 7;  "" -> nothing
            counts[int(c)] += 1
            last[int(c)] = int(step)
    return [{"command": c, "steps_on": n, "last_step": last[c]} for c, n in sorted(counts.items())]


def nearby_alarms(conn: psycopg.Connection, chan: str, start: datetime, end: datetime) -> list[dict]:
    """Other channels' alarms that overlap this one in time (give or take NEARBY)."""
    rows = conn.execute(
        """
        SELECT chan, start_step, end_step FROM anomalies
        WHERE chan <> %s
          AND start_time <= %s            -- it started before this one ended (+ margin)
          AND coalesce(end_time, now()) >= %s   -- and ended after this one started (- margin); open = still going
        ORDER BY start_time
        """,
        (chan, end + NEARBY, start - NEARBY),
    ).fetchall()
    return [{"channel": c, "start_step": s, "end_step": e} for c, s, e in rows]


STD_FLOOR = 0.01      # smallest "normal wiggle" used (1% of half the -1..1 range): avoids dividing by ~0
FLAT_TOL = 1e-4       # a step that changes less than this counts as "not moving"
FLAT_MIN_RUN = 20     # a flatline must stay stuck at least this many steps


def longest_flat_run(x: np.ndarray) -> int:
    """Length of the longest stretch of values that don't change (0 if every step moves)."""
    best = run = 0
    for still in np.abs(np.diff(x)) < FLAT_TOL:
        run = run + 1 if still else 0
        best = max(best, run)
    return best + 1 if best else 0   # n unchanged steps = n + 1 values


def evidence(peak_over_threshold: float) -> str:
    """How strong the alarm is: computed here, so the LLM never has to judge it."""
    if peak_over_threshold < WEAK_BELOW:
        return "weak"
    return "moderate" if peak_over_threshold < STRONG_FROM else "strong"


def classify_shape(before: np.ndarray, during: np.ndarray) -> str:
    """Name the behaviour during the alarm, compared to normal (before).

    Returns one of: "flatline", "spike", "level_shift", "noisier", "unclear".

    Everything is measured in s = before.std(), the "normal wiggle" of this channel,
    so one rule works for busy and quiet channels alike. The rules are checked in
    order and the first match wins:
      1. flatline:    a stuck stretch at least 20 steps long, and at least twice as long
                      as any stuck stretch in normal data (a long run, not a low std over
                      the whole window, because a stuck stretch inside a busy signal
                      still leaves a big std)
      2. spike:       some points are 4+ s from normal, but at most 30% of them:
                      a brief excursion
      3. level_shift: the MEDIAN moved by 2+ s. Median, not mean, so a few extreme
                      points (a spike) can't fake a shift
      4. noisier:     the spread at least doubled
      5. unclear:     none of these. An honest answer: the LSTM found it unexpected,
                      but no simple rule names it

    Tuned by eye on plots of the 105 labelled anomalies. Rough rules:
    expect some borderline cases (a long pulse can read as a level shift).
    During always has 30+ points (it includes the lead-in), so a one-step alarm
    doesn't look like a flatline just because one value has no spread.
    """
    s = max(before.std(), STD_FLOOR)   # a perfectly flat channel gets the floor, not 0
    distance = np.abs(during - before.mean()) / s   # how far each point is from normal, in s
    flat_during = longest_flat_run(during)

    if before.std() > STD_FLOOR and flat_during >= FLAT_MIN_RUN and flat_during >= 2 * max(longest_flat_run(before), 1):
        return "flatline"
    if distance.max() >= 4 and (distance > 3).mean() <= 0.3:
        return "spike"
    if abs(np.median(during) - np.median(before)) / s >= 2:
        return "level_shift"
    if during.std() >= 2 * s:
        return "noisier"
    return "unclear"


def build_facts(conn: psycopg.Connection, chan: str, start_time: datetime) -> dict:
    """The full fact sheet for one finished alarm. JSON-serializable."""
    alarm = get_alarm(conn, chan, start_time)
    first_during = alarm["start_step"] - (SMOOTH - 1)
    n_during = alarm["end_step"] - first_during + 1
    df = get_points(conn, chan, alarm["end_time"], CONTEXT_STEPS + n_during)

    is_during = df["step"] >= first_during
    before, during = df[~is_during], df[is_during]
    if before.empty:
        raise ValueError(f"alarm {chan} @ {alarm['start_step']} has no history before it")

    b, d = before["value"].to_numpy(), during["value"].to_numpy()
    # The peak is measured over the alarm's own steps only: the lead-in can reach back
    # into an earlier alarm close by, and its peak must not be reported as this one's.
    in_alarm = during[during["step"] >= alarm["start_step"]]
    peak = in_alarm.loc[in_alarm["smoothed"].idxmax()]
    threshold = float(during["threshold"].iloc[-1])
    mean_shift = d.mean() - b.mean()
    b_std = b.std()

    return {
        "channel": chan,
        "data_note": DATA_NOTE,
        "alarm": {
            "start_step": alarm["start_step"],
            "end_step": alarm["end_step"],
            "duration_steps": alarm["end_step"] - alarm["start_step"] + 1,
            "duration_seconds": rnd((alarm["end_time"] - alarm["start_time"]).total_seconds()),
            "steps_examined": {"first": int(during["step"].iloc[0]), "last": int(during["step"].iloc[-1])},
        },
        "detector": {
            "threshold": rnd(threshold),
            "peak_smoothed_error": rnd(peak["smoothed"]),
            "peak_step": int(peak["step"]),
            "peak_over_threshold": rnd(peak["smoothed"] / threshold),
            "evidence": evidence(peak["smoothed"] / threshold),
            "largest_single_error": rnd(during["error"].max()),
            "largest_single_error_step": int(during.loc[during["error"].idxmax(), "step"]),
        },
        "before": {"steps": len(before), **stats(b)},
        "during": {"steps": len(during), **stats(d), "mean_prediction": rnd(during["prediction"].mean())},
        "change": {
            "mean_shift": rnd(mean_shift),
            # None (null in JSON) when "normal" had no spread at all: dividing by 0 means nothing
            "mean_shift_in_before_std": rnd(mean_shift / b_std) if b_std > 0 else None,
            "std_ratio": rnd(d.std() / b_std) if b_std > 0 else None,
        },
        "shape": classify_shape(b, d),
        "commands": {
            "before": command_facts(before["cmds"], before["step"]),
            "during": command_facts(during["cmds"], during["step"]),
        },
        "other_channels_alarming": nearby_alarms(conn, chan, alarm["start_time"], alarm["end_time"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Print the fact sheet for every finished alarm of a channel.")
    parser.add_argument("--chan", required=True)
    parser.add_argument("--summary", action="store_true", help="one line per alarm instead of full JSON")
    args = parser.parse_args()

    with connect() as conn:
        starts = [row[0] for row in conn.execute(
            "SELECT start_time FROM anomalies WHERE chan = %s AND end_time IS NOT NULL ORDER BY start_time",
            (args.chan,),
        )]
        for start in starts:
            facts = build_facts(conn, args.chan, start)
            if args.summary:
                a, det, ch = facts["alarm"], facts["detector"], facts["change"]
                print(f"{args.chan} {a['start_step']:>5}-{a['end_step']:<5} | {facts['shape']:11s} | "
                      f"peak x{det['peak_over_threshold']:<6} {det['evidence']:8s} | shift {ch['mean_shift_in_before_std']} std | "
                      f"std ratio {ch['std_ratio']} | cmds during {[c['command'] for c in facts['commands']['during']]} | "
                      f"others {len(facts['other_channels_alarming'])}")
            else:
                print(json.dumps(facts, indent=2))


if __name__ == "__main__":
    main()
