# User Guide

## Installation

```bash
python -m pip install "drr-framework>=4.3.0"
```

Version 4.2.0 only provides `drr-reproduce`. Read the [migration notes](../CHANGELOG.md#upgrading-from-420) before comparing results. If your package index lacks 4.3.0, or you want the example files and notebooks, install from a clone:

```bash
git clone https://github.com/topherchris420/dynamic-resonance-rooting.git
cd dynamic-resonance-rooting
python -m pip install -e ".[notebooks]"
```

The `notebooks` extra adds Jupyter and seaborn. For development tools:

```bash
python -m pip install -e ".[dev]"
pre-commit install
```

## Quick Start

```python
from drr_framework import DynamicResonanceRooting, generate_coupled_oscillator

sampling_rate = 200.0
_, data = generate_coupled_oscillator(
    sampling_rate=sampling_rate,
    target_frequency_hz=12.5,
    random_state=42,
)

drr = DynamicResonanceRooting(embedding_dim=3, tau=2, sampling_rate=sampling_rate)
results = drr.analyze_system(data, multivariate=True, window_size=256)

print(results["resonance_depths"])
print(results["rooting_analysis"]["significant_edges"])
```

## Choosing A Workflow

- Use `examples/physics_lab.py` for coupled oscillator and physical-system
  diagnostics.
- Use `examples/policy_lab.py` for tabular policy observables.
- Use `examples/supervisory_policy_lab.py` for institution panels, supervisory
  caveats, validation-readiness packets, and Tableau exports.
- Use `examples/quickstart_resonance_export.py` for a compact load-detect-export
  demonstration.

## Interpreting Outputs

- `resonances`: dominant frequencies and spectral evidence.
- `resonance_depths`: scalar persistence/stability scores by dimension.
- `resonance_depth_details`: component-level scores and confidence intervals.
- `rooting_analysis`: directed lagged relationships and edge metadata. Its
  `surrogate_method` names the null the edges survived; the default circular
  shift assumes stationarity, and the [FAQ](faq.md) says when to use another.
  `method` names the statistic. A `"whitened_correlation"` run adds
  `whitening`, with each target's autoregressive filter order and coefficients.
- `state_space_analysis`: transition, measurement, likelihood, stability, and
  impulse-response diagnostics.

DRR outputs are research diagnostics. Domain conclusions require separate
validation, calibration, and review.

## Analyze a CSV

### Private browser laboratory

Open the [local CSV laboratory](https://dynamic-resonance-rooting.vercel.app/assets/web-demo/csv-lab.html).
The page reads the selected file in a local Web Worker.
CSV contents are not uploaded, and this page does not use analytics or persistent
browser storage. Its page and worker policies block network connections.

1. Choose a UTF-8, comma-separated file with unique, nonempty column headers, or
   drop it anywhere on the page.
2. Check what the page read. It ticks up to 8 columns that hold changing numbers,
   and names the ones it skipped and why. If a column is an evenly spaced clock in
   seconds, the page takes the sampling rate from it and checks every interval
   against that rate. Otherwise it asks for the rate, and regular sampling remains
   an unchecked assumption recorded in the result.
3. Set the longest delay to check, in samples. The page shows the same delay in
   time units.
4. Choose **Run local analysis**. The first line says which signal moves first and
   by how much. Below it are the evidence against luck, any other pairs that
   passed, and the waveforms. **All the numbers** holds the diagnostics, scores and
   p-values.
5. Export JSON if you want to keep the result. Changing settings invalidates the
   old result. **Clear file / cancel analysis** terminates the worker and discards
   the application's references; it is not a forensic memory wipe.

**What the first line means.** The engine compares delays of one sample or more, so
two slowly changing signals that move at the same moment can pass its test with
either one ahead. Before the page names a leader, the delayed match must also beat
the match with no delay, and the best match in the other order, by more than it
varies between eight equal parts of the recording. If it does not, the page says
that it cannot tell which moves first. This rule only decides the wording. The
scores, p-values and export are the engine's own. The Python command does not apply
the rule, and prints a reminder instead.
[`tests/test_web_csv_answer.py`](../tests/test_web_csv_answer.py) measures the rule
on simulated pairs.

**If DRR finds no clear lead,** the page states the range it searched and offers a
longer one. Each extra search gives luck another chance, so confirm what it finds on
a new recording.

**Expert settings** hold the time column, the number of randomly shifted copies, the
alpha level, the seed, a power-of-two depth window, first differences and the
timeline. The page compares 99 shifted copies, or fewer (at least 19) when a large
file would exceed the work limit. Zero turns the test off. The smallest attainable
p-value is `1 / (copies + 1)`.

**Follow a change in direction.** Choose **Load direction reversal**, then
**Run local analysis**. At 100 Hz, A leads B by two samples (20 ms) before sample
512. B leads A by three samples (30 ms) afterward. The 29 complete windows each
contain 128 samples and advance by 32. Inspect a bar, use the arrow buttons, or
focus the slider and press the arrow keys. Windows spanning the switch mix both
patterns. A change in the strongest pair does not locate an exact change point.

For your own CSV, open **Expert settings** and enable **Show lead-lag timeline**. Choose an integer step
between 1 and the depth window length. The maximum lag must leave at least
three pairs per window. The worker counts every window against the shared
100,000,000-unit budget and limits the timeline to 512 windows. Increase the step
to reduce overlap. Sample indices are zero-based and inclusive. First differences
start at original sample 1. Times use the selected timestamps or the original
sample index divided by the rate. Trailing samples outside the final complete
window still contribute to the whole-record analysis.

The optional JSON `timeline` follows the Python lagged-correlation method. Each
window compares absolute correlations for all directed pairs. A tie within
relative tolerance `1e-12` withholds direction. Outgoing shares normalize the
row sums of the score matrix. Topology drift is one minus cosine similarity
between consecutive matrices. Root migration is base-2 Jensen-Shannon
divergence between consecutive shares. A constant channel or an all-zero
matrix leaves shares unavailable and breaks adjacent comparisons.

**These windows are descriptive only.** Overlapping windows share observations.
Even noise can have a strongest pair. Absolute scores can miss a reversal of
polarity. Whole-record surrogate testing does not adjust for searching across
windows. Use Python to explore its separately fitted whitened timeline.

The browser accepts 32 to 8,192 data rows, up to 32 CSV columns, and files no larger
than 2 MiB. Depth windows range from 8 to 1,024 samples, maximum lag is 128, and
surrogate draws are capped at 999. A work estimate can reject combinations within
those individual limits, and operations stop after 30 seconds. No rows are
silently dropped, sorted, padded, imputed, or resampled. Non-power-of-two records
retain their exact FFT frequency grid. Waveforms use a min/max display envelope;
the analysis uses every accepted sample. Constant or numerically unreliable
signals are rejected. If a very large offset masks small variation, center the
columns upstream, retain that preprocessing record, and choose the corrected CSV.

The separate `browser-csv-1.0` JSON schema records the exact input SHA-256, selected
column order, row counts, settings, seed, adapter version, engine Git blob,
spectra, depth components, score/lag/p-value matrices, and named edges. Keep the
original CSV and the recorded software version to reproduce a run; raw samples
and the source filename are deliberately excluded. Identical bytes, settings,
and versions reproduce the same run ID. Results, column names, and the checksum
can still reveal sensitive information, so review an export before sharing it.

Browser circular-shift screening uses the engine's seeded `mulberry32` generator
and independent admissible configurations sampled with replacement between draws.
The Python CSV API uses NumPy's `default_rng`; identical seeds do not give identical
surrogates or p-values across runtimes. Both use max-statistic adjustment in this
CSV workflow. Neither this browser screen nor the corresponding Python CSV
circular-shift workflow is the separate truncated time-shift (TTS) procedure.
Use Python for larger files, other nulls, fractional differencing, peak confidence,
or the additional experimental mathematical features. These diagnostics do not
establish causation or a calibrated domain prediction.

### Local Python analysis

After installing the package, run `drr-analyze --help` (or
`python -m drr_framework.csv_analysis --help`). The command works locally without
an account or external data service.

```bash
drr-analyze data/raw/coupled_oscillator_sample.csv
```

With only a file name, DRR compares every column that holds changing numbers. It
leaves out clocks and counters, takes the sampling rate from an evenly spaced clock
in seconds, writes to `drr-results/<file name>`, and prints what it chose. If it
cannot read a rate, it stops and asks for `--sampling-rate`. A numeric identifier
that varies can still look like a signal, so check the printed list. For work you
will repeat or publish, name everything:

```bash
drr-analyze data/raw/coupled_oscillator_sample.csv \
  --columns dim_0 dim_1 dim_2 \
  --sampling-rate 200 --time-column time_seconds \
  --window-size 256 --max-lag 4 --n-surrogates 99 \
  --random-state 42 --output-dir results/csv-run-001
```

The terminal prints a short summary: each channel's dominant frequency and
resonance depth, any lead-lag edges that passed the test, and the
interpretation notes. If the input can't be analyzed, the error names the
problem and how to fix it, for example the available column names, the first
irregular timestamp and the sample rate it implies, or a window size that fits.

A destination that you name must not already exist. A successful run writes:

| File | Contents |
| --- | --- |
| `report.md` | Channel frequencies and depth, tested edges, interpretation boundaries, and reproduction settings |
| `analysis.json` | Full spectral and depth results, candidate/significant edges, raw and adjusted p-value matrices, settings, source checksum, and dependency versions |

Matrix rows are sources and columns are targets; `rooting.matrix_columns` records
the exact channel order. Lags are exported in samples and seconds. Undefined
numerical entries are JSON `null`, never nonstandard `NaN`. The run ID hashes the
input checksum, row counts, parameters, and recorded versions. Identical inputs
and settings in the same environment produce identical artifacts; this identifier
is not a signature or proof that a scientific claim is valid.

### Input requirements

- UTF-8 CSV with unique, nonempty headers and at least two distinct signal columns.
- At least 32 rows; the depth window (default 256) must fit after preprocessing.
- Every selected value must be numeric and finite. Constant channels are rejected.
- Rows must contain the header's number of fields, including unselected columns.
- Optional timestamps must be numeric **seconds**, strictly increasing and evenly
  spaced, matching `1 / sampling_rate` within relative tolerance `1e-4` and absolute
  tolerance `1e-9` seconds. Without timestamps, regular sampling is an unchecked
  assumption stated in the report. Date strings require explicit conversion first.

The command never sorts, fills gaps, drops rows, or resamples data. Resolve those
choices upstream and retain the preprocessing record. `--difference` explicitly
analyzes first differences and records the loss of one observation. Differencing
can help with a random walk, but does not establish stationarity for arbitrary data.

For fixed-width fractional differencing, pass `--fractional-order 0.5 --fractional-width 64`
to `drr-analyze` (or pass the corresponding
`fractional_order` and `fractional_width` keywords to `analyze_csv`). The order
must lie strictly between zero and one. The width defaults to 64 observations.
Each output at row *t* uses the current and preceding *width* − 1 rows of each
channel. The first output aligns with input row *width* − 1, counting from zero.
Choose settings on development data and retain historical warm-up observations
when scoring a later period. Score all comparators on the same timestamps.

The finite filter approximates the binomial expansion of the fractional
difference operator. Its weights have a positive sum, so a unit-root component
can survive the filter. Check the [paired synthetic comparison](quant-research-postmortem.md)
before interpreting the resulting lead–lag tests. [Hosking (1981)](https://doi.org/10.1093/biomet/68.1.165)

### Choose the null deliberately

| `--surrogate-method` | Assumption |
| --- | --- |
| `circular_shift` (default) | Stationarity; preserves within-channel dependence apart from a seam |
| `phase_randomization` | Stationary linear Gaussian processes; preserves each channel's periodogram |
| `permutation` | Serial independence; unsuitable for autocorrelated signals |

These assumptions are **not automatically verified**. Consult the
[null-model study](MATH_RESEARCH.md) before drawing conclusions. Spectra use FFT
and edge selection uses max-statistic correction; use the Python API for other
operators.

### Choose the lead-lag statistic

| `--rooting-method` | What it measures |
| --- | --- |
| `lagged_correlation` (default) | The largest absolute correlation between a source and the target's future over lags `1..max-lag` |
| `whitened_correlation` | The same, after filtering both series by the target's own autoregressive filter, so each target's rhythm and memory neither hide a lead nor create a reverse one |

Try `whitened_correlation` when your channels have strong memory or rhythm and
an edge appears in both directions, or an expected edge is missing. The report
names the statistic and each target's filter order, and `analysis.json` records
the choice under `parameters.rooting_method`. In the paired study DRR-WR-001
with AR(1) memory 0.95 on every channel, it recovered a planted edge in 200 of
200 trials against 39 for lagged correlation. Lagged correlation also reported
the reverse edge in 24. Whitening does not remove trends or breaks, so
`--difference` still applies. [How it works and how it was tested](whitened-rooting.md)

`--n-surrogates 0` runs exploration only. Positive surrogate counts still impose a
minimum p-value of `1 / (n_surrogates + 1)`; a report warns when that cannot reach
`--alpha`. No significant edge is not proof of independence. Resonance depth is
descriptive, and statistical direction does not establish causation.

### Track the lead over time

Two signals can take turns leading. A single score for the whole recording can
hide that switch. To compare successive parts of a recording, run

```bash
drr-analyze data/raw/coupled_oscillator_sample.csv \
  --columns dim_0 dim_1 dim_2 --sampling-rate 200 --time-column time_seconds \
  --window-size 256 --timeline-step 128 --output-dir results/lead-timeline
```

This sample has a steady delay. In each of five complete windows, `dim_0`
leads `dim_1` by two samples (0.01 seconds). The last window ends at sample 767.
The remaining 32 samples still contribute to the whole-record analysis.

Use `timeline_step` with Python's `analyze_csv`. Omitting it leaves the original
report unchanged. The step can be any integer from 1 through `window_size`.
Smaller steps give more windows and cost more to compute. The window must
leave at least three pairs at the largest lag, allowing for the maximum local
filter order when whitening. DRR refits the chosen statistic in each window.

Read the timeline in `report.md` or inspect `timeline.windows` in `analysis.json`.

- **Samples and time** refer to the first and last analyzed values, inclusive,
  counting from zero in the original input. Time comes from the timestamp column
  or from sample number divided by sampling rate. After differencing, the first
  window starts after the warm-up rows. Its values can use that earlier history.
- **Strongest pair** ranks all directed pairs by their maximum absolute score.
  It can miss polarity reversals. Scores within a relative tolerance of
  `1e-12` of the maximum share the top rank, so the report withholds a direction.
- **Drift** measures the change in the pattern of directed scores using one
  minus cosine similarity. **Migration** compares each channel's share of total
  outgoing score using base-2 Jensen–Shannon divergence. Both range from 0 to 1.
  Multiplying every score by the same positive factor leaves both unchanged.
  JSON also records the outgoing shares and any fitted whitening orders.
- **Gaps in comparisons** occur when any channel is constant in a window or
  every score is zero. DRR marks that window and resumes comparisons only after
  two consecutive usable windows.

Even independent noise can produce a highest score. Overlapping windows reuse
samples. The timeline supplies no p-values, change alarms, or causal conclusions.
The whole-record surrogate test does not correct for browsing across windows.

### Common fixes

| Error | Next step |
| --- | --- |
| Column not found | Use exact headers; quote names containing spaces |
| Non-finite or nonnumeric value | Inspect the reported column and CSV line; resolve missing data explicitly |
| Timestamps do not match | Check time units, sample rate, duplicates, ordering, and gaps |
| Window exceeds observations | Choose a smaller `--window-size` (minimum 8) or provide more observations |
| Constant channel | Select a varying observable; inspect preprocessing |
| Output directory exists | Choose a new run directory to preserve earlier evidence |

Invalid data or configuration exits with status 2 and no result bundle. The source
file is never modified. Larger channel counts, lag searches, and surrogate budgets
increase computation; start with a small, justified set of observables.
