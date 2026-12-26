-- Storage for the streaming pipeline (Phase 6).
-- Safe to run again: every statement is "IF NOT EXISTS".

-- One row per telemetry point the detector has scored.
CREATE TABLE IF NOT EXISTS points (
    time        TIMESTAMPTZ      NOT NULL,  -- when the replayer sent the point (wall clock)
    chan        TEXT             NOT NULL,  -- channel id, e.g. 'P-1'
    step        INTEGER          NOT NULL,  -- index in the channel's test file
    value       DOUBLE PRECISION NOT NULL,  -- the real telemetry value
    prediction  DOUBLE PRECISION NOT NULL,  -- what the LSTM expected
    error       DOUBLE PRECISION NOT NULL,  -- |prediction - value|
    smoothed    DOUBLE PRECISION NOT NULL,  -- mean of the last 30 errors
    threshold   DOUBLE PRECISION NOT NULL,  -- the channel's alarm level (stored per row so a chart can draw it)
    in_alarm    BOOLEAN          NOT NULL,
    -- The idempotency key: a point redelivered after a crash has the same chan, step and
    -- send time, so inserting it again hits this key and is skipped (ON CONFLICT DO NOTHING).
    -- TimescaleDB requires every unique key on a hypertable to include the time column.
    PRIMARY KEY (chan, step, time)
);

-- Turn it into a hypertable: TimescaleDB splits it into chunks by time (1 day each here),
-- so "the last few minutes" only reads the newest chunk however big the table gets.
SELECT create_hypertable('points', by_range('time', INTERVAL '1 day'), if_not_exists => TRUE);

-- Dashboards ask "this channel, recent time range": index exactly that.
CREATE INDEX IF NOT EXISTS points_chan_time ON points (chan, time DESC);

-- Phase 7: the command flags that were on at each step (e.g. '3,7', or '' for none),
-- so the explainer can say "command 3 was sent just before the alarm".
-- Added with ALTER so an existing database gets it too: old rows get the default ''.
ALTER TABLE points ADD COLUMN IF NOT EXISTS cmds TEXT NOT NULL DEFAULT '';

-- One row per alarm. Small (hundreds of rows, not millions), so a normal table.
CREATE TABLE IF NOT EXISTS anomalies (
    chan        TEXT        NOT NULL,
    start_step  INTEGER     NOT NULL,
    start_time  TIMESTAMPTZ NOT NULL,
    end_step    INTEGER,                    -- NULL while the alarm is still open
    end_time    TIMESTAMPTZ,
    PRIMARY KEY (chan, start_time)          -- one alarm per channel per start: rewriting it updates, never duplicates
);
