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

Layout: `notebooks/` for experiments, `src/` for reusable code.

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
