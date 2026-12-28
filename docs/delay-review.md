# Check an apparent delay before a release

Suppose a device responds to a test signal. A whole-run average can hide a
delay that changes halfway through. Use `drr-delay` on the pre-change and
candidate captures with the same sample period, reference and acceptance
budget. For this test the release is held if **any** window cannot resolve
a forward lag, or if **any** resolved lag exceeds 3,000 µs.

## Reproduce the example

Install from the [repository](../README.md#quick-start). These two commands
use generated broadband inputs. Neither opens a network connection.

```sh
drr-delay --demo steady --subject bench-02 --max-delay-us 3000 --out drr-reviews/steady
drr-delay --demo slip --subject bench-01 --max-delay-us 3000 --out drr-reviews/slip
```

The first fixture has a two-sample lag in every window. The second switches
from two to six samples halfway through. At 1,000 µs per sample the second
command should exit 1. Open `details.json` and locate the first window over
budget by its zero-based `first_sample`. Check against the planted delays
with `python -m pytest tests/test_delay_review.py`.

Open `drr-reviews/slip/index.html` in a browser. Select **Show flagged**
to locate both windows over the example limit. Select one and toggle
**Align by measured lag**. The display shifts the response left six
samples and leaves the unsupported edge blank. Each channel is scaled
independently for display. Alignment is disabled on unresolved windows.
**Save windows CSV** includes all windows even when the filter is on.

The interactive limit starts at 3,000 µs for demos and stays blank for
supplied captures. Changing it only previews a different budget. It
cannot edit the original command result or receipt.

## Use a capture

```sh
drr-delay --input capture.csv --subject build-17 --max-delay-us 3000 --out drr-reviews/build-17
```

Use exactly three columns with this header and at least 128 records.

```csv
time_us,reference,response
0,41.2,1.2
1000,83.7,2.9
2000,11.1,41.3
3000,56.4,83.1
```

Use regularly sampled channels on **the same timebase**. The first signal is
the known driver for the test. Timestamps must be nonnegative integer
microseconds at a constant interval of 1 through 10⁹ µs. Supply finite signal
values with magnitude at most 10¹². Dropouts and reordered samples require
investigation upstream. No rows are imputed or resampled. Maximum size is
2 MiB or 16,384 samples. Use complete blocks of 128. A partial last window
is counted as unresolved and prevents the aggregate from passing.

For the Python API use `drr_framework.delay_review.measure(csv_bytes)` to get
the settings, metrics and per-window diagnostics in memory.

## Interpret the score

1. For each non-overlapping window, the existing `RootingAnalyzer` scores
   both directions over integer lags 1 to 8 using absolute correlation. The
   score has no sign. There is no sub-sample interpolation.
2. A forward peak must beat the best reverse, synchronous and other forward
   scores by at least 0.05. Flat windows, ties and ambiguous peaks abstain.
3. The forward adjusted p-value must be at most 0.05. The null uses 199
   circular shifts with seed 1123 plus the starting sample. The maximum
   statistic corrects across the searched directions and lags within each
   window. There is no across-window correction. The test assumes a suitable
   stationary shift null. It is a diagnostic, not a calibrated release risk.
4. Report the maximum delay and the difference between maximum and minimum
   in microseconds only when **every** window resolves. Otherwise both are
   JSON `null`. The recorded scores are rounded for display after comparison.

Choose a broadband reference, an independently justified sample rate and a
search range suitable for the device. Signals with periodic aliases, a common
driver, unsynchronized clocks or true delays outside the search interval can
mislead even a strong match. This measures relative signal timing. It cannot
establish causal coupling, absolute transport latency or clock drift.

## Automation and privacy

Exit 0 means every window resolved and any supplied upper budget was met.
Exit 1 preserves a failed or incomplete analysis. Exit 2 means invalid input
or an output error. Use a fresh directory and check the exit status.
Interrupted writes can leave an incomplete directory.

The output includes **the private original** `input.csv`, diagnostics in
`details.json`, offline `index.html` and a `vers3dynamics.measurements/v1` receipt in
`receipt.json` for R.A.I.N. ATLAS. It names the build, settings, metrics and
SHA-256 digests of the input and diagnostics. The HTML includes derived
waveform samples. Protect it and exports like the original input.
An input supplied by a caller is labeled
`provided` even if it was simulated. Keep raw captures on the testing machine.
A digest lets a reviewer check bytes against a trusted copy. It does not
identify the device or operator.

## Recompute an archived run

Use the same trusted package and dependency versions, original input,
build ID and budget. Replace `--out` with `--verify` on the original command.
For example, to recheck the slipped control stored in `drr-reviews/slip`, run

```sh
drr-delay --demo slip --subject bench-01 --max-delay-us 3000 --verify drr-reviews/slip
```

This reads the existing directory without modifying it. It regenerates
all windows and compares all four files byte for byte. Any mismatch
returns 2, including a numerical change after a dependency update. An
exactly reproduced failure still returns 1. Save the acceptance budget
separately with your test plan. It does not affect the measured delay.
