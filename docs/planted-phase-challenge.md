# Same spectrum, different relationship

Can the [Competing Hypothesis Engine](competing-hypotheses.md) find a
deliberately planted lag when a power plot cannot distinguish the target
from an independent control? This synthetic benchmark tests an existing
estimator; it adds no detection rule to production.

## Challenge design

For each seed, generate independent standard-normal sequences X and Y₀.
Keep X fixed throughout the trial. For each alternative Y, choose a
nested random subset of Y₀'s positive-frequency FFT bins, excluding
DC and the even-length Nyquist bin. Keep every magnitude from Y₀.
At selected bin *k*, replace the target phase with
`phase(X[k]) − 2π k × 2 / N`, where N is the number of samples. Inverse
transform to real samples. The phase offset is that of a circular delay of
two samples. Y₀ is the independent control, not another fit to the data.

Within each paired comparison, Y and Y₀ have the same entire
periodogram, mean, variance, total power and circular autocorrelation to
numerical tolerance. Their sample histograms are not necessarily identical.
In this particular Gaussian fixture, the replacement phases are uniformly
distributed and independent across bins before observing X, so the
target's **univariate distribution** also stays the same in law. The
planted structure is the alignment between X and Y, not a single-channel
power peak. A spectrum-only classifier with just the two *individual*
power spectra has no information to separate the arms; the cross-spectrum
is different and was not matched.

The engine sees only each aligned pair, never the selected bins or the
label. Its usual truncated-time-shift test uses three bins, up to three
positive lags in both directions, and Holm adjustment over those six
tests. A strict recovery calls for both adjusted rejection at the
prespecified X-leading-Y lag of two and strictly positive held-out score
gain (additional source history versus target history alone). Report any
Holm rejection separately: an arbitrary rejection is not recovery of the
planted lag. Under the independent control, any Holm rejection is a false
alarm across the six-test family.

## Results

96 trials per row, seeds **1608–1703**, 512 samples per trial. The maximum
absolute FFT magnitude mismatch against the paired control was
**2.84 × 10⁻¹⁴**.

| Target | Any Holm rejection | Correct direction + lag rejection | Correct rejection + positive held-out gain | Misses under strict rule |
| --- | ---: | ---: | ---: | ---: |
| Independent control | **2/96 false alarms** | 0/96 | 0/96 | Not applicable |
| 13/255 bins linked (~5%) | 2/96 | 0/96 | **0/96** | 96 |
| 64/255 bins linked (~25%) | 11/96 | 4/96 | **2/96** | 94 |
| 191/255 bins linked (~75%) | 96/96 | 96/96 | **96/96** | 0 |

The independent family-wise false-alarm estimate is **2.1%** (Wilson 95%:
0.6–7.3%). Zero recoveries at the weakest setting does not establish zero
population power (Wilson upper bound about 3.8%). The weak and moderate
misses are part of the result, not grounds for moving the threshold.
The holdout is a chronological scoring split within a generated record,
not an independent experiment. The rows also share the same random inputs
within each seed; the reported per-row Wilson intervals are not paired
comparisons across rows.

**Scope:** this is a synthetic, Gaussian, circular construction with an
injected relative lag. With matched power, strong cross-phase structure was
still recoverable here, but sparse structure generally was not. It is not
evidence of causation, hidden-message recovery in real data, or a general
bound on the estimator's sensitivity. The primary methodological reference
is the [truncated-time-shift test of Yuan and Shou](https://doi.org/10.1371/journal.pbio.3002758).
Unlike DRR's [phase-closure pilot](spectral-randomness-pilot.md), this
challenge scores the **existing two-series lag engine**, not an oracle
test that is told the linked Fourier bins.

## Replay

```bash
python -m pip install -e '.[dev]'
OPENBLAS_NUM_THREADS=1 python -m drr_framework.planted_phase_benchmark \
  --trials 96 --seed 1608 --samples 512 --output /tmp/phase-challenge.json
python -m pytest -q tests/test_planted_phase_benchmark.py
```

[Recorded JSON](../results/expected/planted_phase_challenge.json) includes
counts, Wilson intervals, median held-out gain, and the observed
floating-point magnitude mismatch. Compare counts exactly; allow for
floating-point differences in the replay's continuous values.

The [comparative benchmark](phase-linkage-comparison.md) evaluates the native
and common-calibrated DRR scores alongside linear, spectral and nonlinear
baselines, with separate endpoints for known-lag detection and blind recovery.
