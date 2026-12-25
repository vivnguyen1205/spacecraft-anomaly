"""Operator dashboard: live telemetry, predictions and alarms (Phase 6.3).

Reads from TimescaleDB (written by the detector service) and refreshes itself.

Run from the project root:
    streamlit run services/dashboard/app.py
then open http://localhost:8501
"""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:   # streamlit runs this file as a script, so make `src` importable
    sys.path.insert(0, str(ROOT))

from src.storage import queries  # noqa: E402
from src.storage.db import connect  # noqa: E402

# Chart colours (reference data-viz palette). Real and predicted are categorical slots 1 and 2;
# the alarm band uses the reserved "critical" status colour, always paired with a text label.
REAL = "#257de0"
PREDICTED = "#f47230"
CRITICAL = "#dc3c3d"
NEUTRAL = "#666666"

WINDOWS = {
    "Last 1 minute": timedelta(minutes=1),
    "Last 5 minutes": timedelta(minutes=5),
    "Last 30 minutes": timedelta(minutes=30),
    "Everything": None,
}

st.set_page_config(page_title="Spacecraft telemetry", layout="wide")


@st.cache_resource
def get_conn():
    """One database connection, shared across refreshes.

    autocommit: every query sees the newest committed rows and no transaction stays
    open between refreshes (an idle open transaction would hold back Postgres cleanup).
    """
    conn = connect()
    conn.autocommit = True
    return conn


def alarm_bands(alarm_df: pd.DataFrame, since: datetime, until: datetime) -> pd.DataFrame:
    """Alarm periods clipped to the visible window, each at least wide enough to see."""
    if alarm_df.empty:
        return pd.DataFrame(columns=["start", "end", "label"])
    min_width = (until - since) / 300   # a one-step alarm would otherwise be 0 pixels wide
    rows = []
    for _, a in alarm_df.iterrows():
        start = a["start_time"]
        end = a["end_time"] if pd.notna(a["end_time"]) else until   # open alarm: up to now
        if end < since or start > until:
            continue
        end = max(end, start + min_width)
        steps = f"steps {a['start_step']}–{a['end_step']}" if pd.notna(a["end_step"]) else f"from step {a['start_step']} (open)"
        rows.append({"start": max(start, since), "end": min(end, until), "label": f"Alarm, {steps}"})
    return pd.DataFrame(rows, columns=["start", "end", "label"])


def band_layer(bands: pd.DataFrame) -> alt.Chart:
    return (
        alt.Chart(bands)
        .mark_rect(color=CRITICAL, opacity=0.35)
        .encode(x="start:T", x2="end:T", tooltip=[alt.Tooltip("label:N", title="")])
    )


def value_chart(df: pd.DataFrame, bands: pd.DataFrame, x_scale: alt.Scale, downsampled: bool) -> alt.Chart:
    """Real vs predicted value. One y-axis; alarm periods shaded."""
    base = alt.Chart(df).encode(x=alt.X("time:T", title="time (UTC)", scale=x_scale, axis=alt.Axis(labelExpr="utcFormat(datum.value, '%H:%M:%S')")))
    layers = [band_layer(bands)]
    if downsampled:   # min-max band: every spike in a bucket stays visible
        layers.append(base.mark_area(color=REAL, opacity=0.25).encode(y="value_min:Q", y2="value_max:Q"))

    lines = (
        base.transform_fold(["prediction", "value"], as_=["series", "y"])
        .transform_calculate(series="datum.series == 'value' ? 'Real' : 'Predicted'")
        .mark_line(strokeWidth=1.5)
        .encode(
            y=alt.Y("y:Q", title="value"),
            color=alt.Color("series:N", scale=alt.Scale(domain=["Real", "Predicted"], range=[REAL, PREDICTED]),
                            legend=alt.Legend(title=None, orient="top", direction="horizontal")),
        )
    )
    layers.append(lines)

    # Hover: a vertical rule at the nearest time, with both values in a tooltip
    hover = alt.selection_point(fields=["time"], nearest=True, on="pointerover", empty=False, clear="pointerout")
    layers.append(
        base.mark_rule(color=NEUTRAL, strokeWidth=1)
        .encode(
            opacity=alt.condition(hover, alt.value(0.6), alt.value(0)),
            tooltip=[alt.Tooltip("time:T", title="time (UTC)", format="%H:%M:%S.%L", formatType="utc"),
                     alt.Tooltip("value:Q", title="real", format=".3f"),
                     alt.Tooltip("prediction:Q", title="predicted", format=".3f")],
        )
        .add_params(hover)
    )
    return alt.layer(*layers).properties(height=260)


def error_chart(df: pd.DataFrame, bands: pd.DataFrame, x_scale: alt.Scale) -> alt.Chart:
    """Smoothed error vs the alarm threshold. One y-axis; alarm periods shaded."""
    base = alt.Chart(df).encode(x=alt.X("time:T", title="time (UTC)", scale=x_scale, axis=alt.Axis(labelExpr="utcFormat(datum.value, '%H:%M:%S')")))
    error = base.mark_line(color=REAL, strokeWidth=1.5).encode(y=alt.Y("smoothed:Q", title="smoothed error"))
    threshold = df["threshold"].iloc[-1]
    rule = alt.Chart(pd.DataFrame({"y": [threshold]})).mark_rule(color=NEUTRAL, strokeDash=[4, 4]).encode(y="y:Q")
    label = (
        alt.Chart(pd.DataFrame({"y": [threshold], "text": [f"threshold {threshold:.3f}"]}))
        .mark_text(align="left", dx=4, dy=-6, color=NEUTRAL, fontSize=11)
        .encode(y="y:Q", x=alt.value(0), text="text:N")
    )
    hover = alt.selection_point(fields=["time"], nearest=True, on="pointerover", empty=False, clear="pointerout")
    hover_rule = (
        base.mark_rule(color=NEUTRAL, strokeWidth=1)
        .encode(
            opacity=alt.condition(hover, alt.value(0.6), alt.value(0)),
            tooltip=[alt.Tooltip("time:T", title="time (UTC)", format="%H:%M:%S.%L", formatType="utc"),
                     alt.Tooltip("smoothed:Q", title="smoothed error", format=".3f")],
        )
        .add_params(hover)
    )
    return alt.layer(band_layer(bands), error, rule, label, hover_rule).properties(height=180)


# --- Sidebar: what to show ---
conn = get_conn()
st.sidebar.title("🛰️ Telemetry")
available = queries.channels(conn)
if not available:
    st.info("No data yet. Start the detector and the replayer (see the README), then this page fills in.")
    st.stop()

chan = st.sidebar.selectbox("Channel", available)
window_name = st.sidebar.radio("Time range", list(WINDOWS), index=1)
auto = st.sidebar.toggle("Auto-refresh", value=True)
every = st.sidebar.select_slider("Refresh every", options=[1, 2, 5, 10], value=2, format_func=lambda s: f"{s} s")


@st.fragment(run_every=every if auto else None)
def live_view() -> None:
    """Everything that refreshes. Only this part re-runs, not the whole page."""
    newest = queries.latest(conn, chan)
    if newest is None:
        st.info(f"No points for {chan} yet.")
        return

    # The window ends at the channel's newest point, so a finished replay can still be inspected.
    until = newest["time"]
    span = WINDOWS[window_name]
    if span is None:
        since = conn.execute("SELECT min(time) FROM points WHERE chan = %s", (chan,)).fetchone()[0]
    else:
        since = until - span
    df, bucket_s = queries.series(conn, chan, since, until)
    chan_alarms = queries.alarms(conn, chan)
    age = (datetime.now(timezone.utc) - newest["time"]).total_seconds()

    # --- Status row ---
    st.title(f"Channel {chan}")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        if newest["in_alarm"]:
            st.error("🔴 **ALARM**: smoothed error above threshold")
        else:
            st.success("🟢 **Normal**")
    c2.metric("Latest value (step)", f"{newest['value']:.3f}", help=f"step {newest['step']}")
    c3.metric("Smoothed error / threshold", f"{newest['smoothed']:.3f} / {newest['threshold']:.3f}")
    c4.metric("Alarms on this channel", len(chan_alarms))
    freshness = "live" if age < 10 else f"last point {timedelta(seconds=int(age))} ago"
    st.caption(
        f"{newest['n_points']:,} points stored · {freshness} · "
        + (f"showing {len(df):,} buckets of {bucket_s * 1000:,.0f} ms each (min–max band)" if bucket_s else f"showing all {len(df):,} points")
    )

    # --- Charts: same time axis, one y-axis each ---
    since = max(since, df["time"].min())   # don't draw empty axis before the data begins
    x_scale = alt.Scale(type="utc", domain=[since.isoformat(), until.isoformat()])
    bands = alarm_bands(chan_alarms, since, until)
    st.altair_chart(value_chart(df, bands, x_scale, bucket_s is not None), width="stretch")
    st.altair_chart(error_chart(df, bands, x_scale), width="stretch")

    # --- Alarm list (also the table view of the alarm bands) ---
    st.subheader("Alarms (all channels, times in UTC)")
    all_alarms = queries.alarms(conn)
    if all_alarms.empty:
        st.write("No alarms yet.")
    else:
        table = all_alarms.assign(
            status=all_alarms["end_time"].isna().map({True: "🔴 open", False: "closed"}),
            duration_s=(all_alarms["end_time"] - all_alarms["start_time"]).dt.total_seconds().round(2),
        )[["status", "chan", "start_step", "end_step", "start_time", "duration_s"]]
        st.dataframe(table, hide_index=True, width="stretch")

    with st.expander("Latest points (table)"):
        st.dataframe(df.tail(20).iloc[::-1], hide_index=True, width="stretch")


live_view()
