# spacecraft-anomaly

Detecting anomalies in real NASA spacecraft telemetry, with the goal of replaying it as a live stream, flagging anomalies with an ML model, and having an LLM write a plain-English explanation of each one for an operator.

## Data

NASA SMAP (Soil Moisture Active Passive satellite) and MSL (Curiosity rover) telemetry from Hundman et al., KDD 2018, [*Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding*](https://github.com/khundman/telemanom).

- 82 channels (55 SMAP, 27 MSL), 105 labelled anomaly sequences.
- Each channel has a `train` file (normal operation) and a `test` file (contains the anomalies). Column 0 is the telemetry value; the other columns are command flags.
- Values are anonymized and scaled to roughly -1..1, so channel codes like `P-1` don't say what is physically measured.

**Label quirks found during exploration:**
- `P-2` appears twice in the labels file with slightly different ranges (`[5350, 6575]` and `[5300, 6420]`), which looks like a duplicate.
- `T-10` has data files but no labels, so it is excluded from evaluation.
- That leaves 81 labelled channels.

**Known limitation:** researchers have argued that some anomalies in this benchmark are trivially easy or mislabelled. A-1 below is an example.

## Setup

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
kaggle datasets download -d patrickfleith/nasa-anomaly-detection-dataset-smap-msl   # unzip into data/
curl -o data/labeled_anomalies.csv https://raw.githubusercontent.com/khundman/telemanom/master/labeled_anomalies.csv
```

Layout: `notebooks/` for experiments, `src/` for reusable code, `services/` for the streaming pipeline, `scripts/` for long batch jobs.

**Run the streaming pipeline** (needs Docker and the trained models from `scripts/train_all_lstm.py`), each command in its own terminal:

```bash
docker compose up -d                                                         # Redis
python -m services.detector.detector                                         # waits for data
python -m services.monitor.lag                                               # optional: backlog every second
python -m services.replayer.replayer --channels P-1 --rate 100 --reset       # the "fake spacecraft"
```

## Results

### Phase 1: what the anomalies look like ([notebook](notebooks/01_explore.ipynb))

7 channels plotted (5 SMAP, 2 MSL). The main finding: **most anomalies stay inside the normal value range.** Only S-1 (stuck at -1) and A-1 (a single dip) clearly leave it. The others are about behaviour over time: flatlines (P-1), amplitude changes (M-1, T-1), a level shift with slow recovery (E-3) and a break in a sawtooth rhythm (C-1). Label boundaries are also loose: E-3's label starts about 550 steps before any visible change.

### Phase 2: rolling z-score baseline ([notebook](notebooks/02_baseline.ipynb), [code](src/detectors/baseline.py))

For each time step, the detector computes how many standard deviations the value is from the mean of the previous `window` values. It uses only past values, so it works unchanged on a live stream. A step is flagged when |z| > k.

Sanity check on 3 channels (S-1 and A-1: point anomalies; P-1: contextual flatlines):

| window | k | S-1 caught · false alarms | A-1 caught · false alarms | P-1 caught · false alarms | P-1 precision |
|---|---|---|---|---|---|
| 50 | 2 | 1/1 · 627 | 1/1 · 0 | 3/3 · 617 | 0.11 |
| 50 | 3 | 1/1 · 148 | 1/1 · 0 | 3/3 · 139 | 0.19 |
| 50 | 4 | 1/1 · 0 | 1/1 · 0 | 3/3 · 38 | 0.31 |
| 100 | 2 | 1/1 · 625 | 1/1 · 0 | 3/3 · 464 | 0.13 |
| 100 | 3 | 1/1 · 0 | 1/1 · 0 | 3/3 · 86 | 0.26 |
| 100 | 4 | 1/1 · 0 | 1/1 · 0 | 1/3 · 11 | 0.21 |
| 250 | 2 | 1/1 · 612 | 1/1 · 0 | 3/3 · 407 | 0.11 |
| 250 | 3 | 1/1 · 0 | 1/1 · 0 | 2/3 · 87 | 0.08 |
| 250 | 4 | 0/1 · 0 | 1/1 · 0 | 0/3 · 0 | n/a |

*"Caught" = at least one flag inside the labelled range. False alarms = flagged time steps outside every labelled range. Precision = flags inside / all flags.*

**Takeaways**
- **The baseline can't detect P-1's flatlines.** Its flags fall on ordinary spikes near the flatlines rather than on the flatlines themselves. A flatline is a change in *pattern* (the signal stops moving), not an extreme value. This is the motivation for a sequence model (Phase 4).
- **Lowering k mostly adds false alarms.** Going from k = 3 to k = 2 multiplies false alarms 4–7× but catches almost nothing new.
- **Even easy anomalies depend on the settings.** S-1 is missed at window 250, k = 4: a long window of its normal switching has a large std.
- **A-1 is trivial.** Every setting catches it with zero false alarms.

**Limitations:** this covers only 3 channels and is a sanity check, not a benchmark. No best setting is chosen, because picking one by looking at test labels would be data leakage. False alarms are counted per time step rather than per event, and "caught" overstates performance (P-1 at k = 2 scores 3/3 while 89% of its flags are wrong). Phase 3 replaces this with event-level precision, recall and F1 across all 81 channels.

### Phase 3: evaluation framework ([notebook](notebooks/03_evaluation.ipynb), [code](src/evaluation/metrics.py))

Detectors are scored at the **event level**: consecutive flagged steps are grouped into one alarm event, a labelled anomaly counts as caught (TP) if any alarm overlaps it and missed (FN) otherwise, and an alarm that overlaps no anomaly is a false alarm (FP). Counts are summed over all 81 labelled channels before computing precision, recall and F1. A **random detector** that ignores the data is scored the same way, as a control.

**Baseline results (rolling z-score, window 100, k 3), event-level**

| | Channels | Caught | False alarms | Missed | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| All | 81 | 88 | 1,580 | 16 | 0.053 | 0.846 | 0.099 |
| MSL | 27 | 30 | 438 | 6 | 0.064 | 0.833 | 0.119 |
| SMAP | 54 | 58 | 1,142 | 10 | 0.048 | 0.853 | 0.091 |

**F1 under three scoring methods**

| Method | Baseline | Random (0.1% of steps) | Random (1%) | Random (5%) |
|---|---|---|---|---|
| Point-wise | 0.042 | 0.002 | 0.018 | 0.071 |
| Point-adjusted | 0.914 | 0.883 | **0.951** | 0.850 |
| Event-level | 0.099 | **0.104** | 0.033 | 0.009 |

**Takeaways**
- **The baseline catches most anomalies but is unusable as an alarm system:** about 18 false alarms per real one, concentrated in a few noisy channels (F-1, F-2 and P-3 produce 100–200 each).
- **Point-adjusted scoring inflates everything.** It counts a whole anomaly as detected if any one step is flagged. The baseline jumps from F1 0.10 to 0.91, and a random detector scores 0.95, higher than the baseline. This widely used metric can't separate a detector from coin flips.
- **At event level, the baseline is no better than chance** (0.099 vs 0.104 for sparse random flags). 12.5% of test steps are inside labelled anomalies, and labels average 612 steps, so random alarms land in them fairly often.
- **Every future detector is reported against both the baseline and the random control.** The LSTM has to beat both.

**Limitations:** random scores come from a single seed; only one baseline setting was scored; micro-averaging lets noisy channels dominate precision; "any overlap" event matching is still lenient towards long anomalies.

### Phase 4: LSTM forecasting detector ([notebook](notebooks/04_lstm.ipynb), [code](src/detectors/lstm.py), [training script](scripts/train_all_lstm.py))

One model per channel predicts the next value from the previous 250 (2 stacked LSTM layers of 80 units, dropout 0.3, about 78k parameters). It is trained on the first 80% of the channel's normal data with early stopping on the last 20%, split by time. On test data the absolute prediction error is smoothed (trailing mean over 30 steps) and flagged when it exceeds mean + 3 std of the smoothed validation error. Training all 81 channels took 2.5 hours on a laptop CPU.

**Event-level results, all 81 channels**

| Detector | Caught | False alarms | Missed | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Random (best rate) | | | | | | 0.104 |
| Rolling z-score baseline | 88 | 1,580 | 16 | 0.053 | 0.846 | 0.099 |
| **LSTM** | **92** | **558** | **12** | **0.142** | **0.885** | **0.244** |

| LSTM by spacecraft | Caught | False alarms | Missed | F1 |
|---|---|---|---|---|
| MSL (27 channels) | 31 | 105 | 5 | 0.360 |
| SMAP (54 channels) | 61 | 453 | 7 | 0.210 |

**Takeaways**
- **The LSTM is the first detector that clearly beats chance:** F1 0.244 vs about 0.10 for both the baseline and random. It catches slightly more anomalies than the baseline, with about a third of the false alarms.
- **It is still too noisy for operators:** about 6 false alarms per real anomaly. Three channels (T-1, E-5, A-7) produce half of them.
- **Predicting better is not detecting better.** On 44 of 81 channels the LSTM forecasts worse than "repeat the last value". The 37 channels where it forecasts better are the busy ones, and they produce 87% of its false alarms.
- **A forecaster can't see a signal going quiet.** P-1's anomalies are flatlines, which are easy to predict, so the error drops during them and all three are missed.
- **Point-adjusted F1 ranks the detectors backwards** (LSTM 0.594, baseline 0.914, random 0.951), because it rewards flagging many steps.

**Limitations:** a single setting (smoothing 30, k 3) and training seed; a simple mean + k·std threshold instead of the paper's nonparametric dynamic thresholding and false-alarm pruning; one step ahead instead of the paper's ten.

### Phase 5: streaming pipeline ([notebook](notebooks/05_streaming.ipynb), [services](services/), [online detector](src/detectors/online.py))

```
replayer  ──XADD──▶  Redis Stream "telemetry"  ──XREADGROUP──▶  detector service  ──▶  alarms (Redis hash "anomalies")
(test .npy files,         (append-only log,          (consumer group,        (per-channel LSTM,
 fixed rate)               persisted to disk)          XACK after handling)     250-value window)
```

- **Replayer** sends one point per channel every 1/rate seconds. Each step is scheduled at `start + step / rate` rather than sleeping a fixed interval, so per-send overhead doesn't build up into drift (200 steps at 20/s took 10.0 s).
- **Detector** keeps, per channel, the last 250 values and the last 30 errors, and turns each point into a prediction, an error, a smoothed error and an alarm state. Fed P-1's test file one point at a time, it raises **exactly the same alarms as the offline batch code** (steps 5017 and 7339–7343; predictions agree to 2e-7).

**Crash recovery (at-least-once delivery).** The detector reads through a consumer group and acknowledges each entry only after handling it. Test: 200 points, consumer killed after handling 57.

| | Result |
|---|---|
| Pending after the crash | 4 (the last batch: delivered, not acked) |
| Handled after restart | 144 (4 pending + 140 new) |
| Unique points handled / still pending | 200 / 0 |
| Handled twice | 1 (the point being handled at the moment of the crash) |

Repeats are made harmless: the detector skips steps it has already seen for a channel (a duplicate would corrupt the 250-value window), and alarms are stored by key (`P-1:5017`), so a rewrite overwrites rather than duplicates.

**Backpressure.** P-1 replayed at increasing rates; lag = entries waiting for the detector.

| Replay rate | Detector | Peak backlog | Time to catch up after the burst |
|---|---|---|---|
| 100 points/s | one prediction per point (~170/s) | 0 | — |
| 500 points/s | one prediction per point (~170/s) | 3,879 (alarms ~25 s late) | 36 s |
| 500 points/s | **batched**, up to 100 per forward pass (~1,000/s) | 9 | — |
| 2,000 points/s | batched (~1,000/s) | 5,604 | 6 s |

**Takeaways**
- **The queue absorbs bursts but can't fix a slow consumer.** Below capacity the backlog stays at zero; above it, it grows by (in − out) every second and alarms arrive later and later. No data was lost in any run.
- **A spacecraft can't be slowed down**, so classic backpressure (making the producer wait) isn't an option: the detector has to keep up.
- **Batching gave about 5× throughput with identical alarms.** Every point's window only contains earlier points, so predicting a batch at once changes nothing but speed. Reads return whatever is waiting, so batches don't add delay at low rates.
- **Scaling out needs partitioning by channel.** A consumer group hands entries to whichever consumer asks, which would split one channel's points across detectors and break their windows. More detectors means splitting channels between them (or one stream per channel), the same idea as Kafka partitions.

**Limitations:** detector state lives in memory, so after a restart a channel's window is refilled from the end of its training data instead of the last values it saw (it should be rebuilt from the stream); one detector process; tested on P-1 only; Redis is a single node.

### Phase 6: storage + dashboard ([notebook](notebooks/06_storage.ipynb), [schema](src/storage/schema.sql), [writer](src/storage/writer.py), [dashboard](services/dashboard/app.py))

```
replayer → Redis → detector ──(one transaction per batch, then XACK)──▶ TimescaleDB ──▶ Streamlit dashboard
```

- **Storage:** every scored point goes into a TimescaleDB hypertable `points` (chunked by day), and every alarm into `anomalies`. The detector writes each batch in one transaction and acknowledges it in Redis only after the commit.
- **Idempotent writes:** the primary key `(chan, step, time)` plus `ON CONFLICT DO NOTHING` makes a redelivered point a no-op. `time` is the replayer's send time, carried in the message, so a redelivery has the same key.
- **Dashboard:** status, real vs predicted, smoothed error vs threshold, shaded alarms and an alarm list, refreshing every 2 s. Above 1,500 points it downsamples with `time_bucket`: a min–max band for the value and the max for the error, so spikes aren't averaged away.

| Test | Result |
|---|---|
| Batch insert vs one row + commit at a time | 11,485 vs 411 rows/s (28×) |
| Clean run, P-1 | 8,505 rows, 2 alarms, 0 pending |
| `kill -9` mid-run, then restart | 8,505 unique rows, same 2 alarms, 0 pending |
| Whole stream redelivered (group rewound) | still 8,505 rows and 2 alarms |

**Limitations:** Streamlit re-runs Python per viewer and refresh (fine for one operator, not for many); only a few channels tested. Query-plan checks (`EXPLAIN ANALYZE`), scale tests, compression and continuous aggregates are deferred to Phase 8, when all 81 channels provide enough data for performance to matter.
