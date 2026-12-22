# Signed lead–lag pilot: keep the baseline

**Decision:** do not replace the default DRR detector with this whitening variant.
For a polarity reversal diagnostic, start with plain signed lag correlation.
Do not treat an alarm as proof that the underlying connection changed.

This uses the original archived DRR fingerprint from the earlier breakdown
study at base `bc0557cef6877ca621dfc5d1598cf706427cd431`. It compares that
fingerprint with the archived signed-correlation features and a new,
fit-only target-whitened signed-correlation variant. The new pilot changes
no existing file, default, or archived result.

## Result on 560 synthetic evaluation episodes

Each scenario has 80 episodes, disjoint from 120 calibration episodes.
Delay is in samples; a miss or an early alarm costs 256. Lower is better.

| Change | Archived DRR | Plain signed | Whitened signed |
|---|---:|---:|---:|
| Reversal | 204.07 | 78.96 | 79.61 |
| Abrupt drop | 186.50 | 154.53 | 191.18 |
| Lag shift | 217.57 | 215.55 | 143.43 |
| Gradual drop | 190.43 | 177.49 | 200.45 |
| Pooled | 199.64 | 156.63 | 153.67 |

The 2.97-sample pooled improvement missed the fixed eight-sample screen.
Whitening reduced stable/variance alarm counts from 7/9 to 2/4 out of 80 each,
but raised common-driver alarms from 31/80 to 53/80. That challenge changes
observable dependence without changing the simulated direct connection.
A detector may notice this, but cannot tell the two explanations apart.
The plain signed detector also raised more alarms than archived DRR on both nulls
(archive: 4 stable and 5 variance). This is not a drop-in replacement.

**Next research decision:** if resuming, test raw signed correlation as a
separate reversal diagnostic with labeled bench traces and explicit
negative controls. Test whether a reference channel resolves the common-driver
ambiguity before trying to optimize the pooled score. Keep this failure record.
Do not tune against this same evaluation set.

## Replay

From the pinned checkout, with NumPy, SciPy and the repo's Python dependencies:

```sh
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python experiments/signed_lag_pilot/test_pilot.py
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python experiments/signed_lag_pilot/run.py signed-lag-replay.json
```

Local run used Python 3.12, NumPy 2.3.5 and SciPy 1.17.0. Four pilot checks
and 34 existing breakdown/whitened-rooting tests passed. See
[protocol](PROTOCOL.md) for the design fixed before scoring and
[full results](RESULTS.json) for all cutoffs, episode seeds and outcomes.
No physical sensor, external data, or trading performance was evaluated.
