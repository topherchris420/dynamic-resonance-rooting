<h1 align="center">Dynamic Resonance Rooting</h1>

<p align="center"><strong>See the rhythm. Inspect which signal moves first.</strong></p>

<p align="center">
  <a href="https://dynamic-resonance-rooting.vercel.app/#lab"><strong>Try the live lab</strong></a> ·
  <a href="#quick-start">Analyze your own CSV</a> ·
  <a href="#what-the-evidence-says">What the evidence says</a> ·
  <a href="paper/drr-v3/main.pdf">Read the paper</a>
</p>

Dynamic Resonance Rooting (DRR) finds the rhythms in a set of time series and checks which signals tend to move first. Give it two or more regularly sampled signals, such as sensor channels or prices, and it reports each signal's dominant frequency, how strong and steady that rhythm is (*resonance depth*), and which signal leads which, by how many samples, with a significance test against chance.

The project also asks a harder question in public: **when does that structure improve predictions on data a model hasn’t seen?** Some tests say yes and some say no; both are reported below.

<a id="film"></a>
<a id="film-the-mathematics-of-where"></a>

**A Beat Apart** · A 43-second binaural film from Vers3Dynamics

<p align="center">
  <a href="https://dynamic-resonance-rooting.vercel.app/assets/film/a-beat-apart.html">
    <img src="assets/film/a-beat-apart-preview.webp" alt="Play A Beat Apart. Two luminous jellyfish, one gold and one blue, pulse to a marimba and a glass bell." width="900">
  </a>
</p>

**Put on headphones.** Gold plays the marimba. Blue plays glass. Close your eyes as they trade places. Can you still tell which one leads?

[Watch with English captions](https://dynamic-resonance-rooting.vercel.app/assets/film/a-beat-apart.html) · [Run DRR on the film’s timing data](https://dynamic-resonance-rooting.vercel.app/assets/film/a-beat-apart.html#timing) · [Repository MP4](assets/film/a-beat-apart.mp4) · [Previous film, The Alpha Audition](https://dynamic-resonance-rooting.vercel.app/assets/film/the-alpha-audition.html)

[Timing and replay measurements](docs/circular-surrogates.md#validation-and-measured-results) · [Planted-delay study](docs/whitened-rooting.md) · [Perpetual-futures holdout](experiments/perp_alpha/README.md) · [Sealed January forecast](https://github.com/topherchris420/dynamic-resonance-rooting/blob/75a9b18a470c21b819d6ee6c7f537e2a3968de83/experiments/alpha_validation/forecasts/2027-01.json)

## Quick start

### 1. Try it in your browser (no install)

The [live lab](https://dynamic-resonance-rooting.vercel.app/#lab) streams three simulated signals with a known answer and runs the real DRR engine on each window. Pick an experiment (**Weak link**, **Cut the link**, **Pure rhythm**, **Noisy sensor**) or move the sliders, then compare what DRR found with the ground truth. **Copy link** shares your settings; **Save window JSON** keeps the samples, settings, surrogate seed and outputs.

**Have a recording?** Drop its CSV into the [private CSV lab](https://dynamic-resonance-rooting.vercel.app/assets/web-demo/csv-lab.html) and choose **Run local analysis**. The page finds the signals and the sampling rate, then says which one moves first, by how much, and whether luck could explain it. The file never leaves your browser. No file handy? [Start with the example](https://dynamic-resonance-rooting.vercel.app/assets/web-demo/csv-lab.html#first-experiment).

<details>
<summary>Run the lab locally or replay a saved window</summary>

From the repository root, run `python -m http.server 8000 --bind 127.0.0.1` and visit [the local lab](http://127.0.0.1:8000/#lab). With Node.js installed, replay a saved window with `node scripts/replay_browser_window.cjs ~/Downloads/drr-window-1.json`. A match reports `"reproduced": true`. [Browser engine](assets/web-demo/drr-engine.js) · [Python parity tests](tests/test_web_engine_parity.py)

</details>

### 2. Install and run a known example

Requires Python 3.8 or newer. The CSV, delay and monitoring commands need DRR 4.3.0 or newer. If your package index only offers 4.2.0, [install from a checkout](docs/user-guide.md#installation).

**Upgrading from 4.2.0?** Recheck every reported lead–lag edge. The default test now shifts whole series and corrects across pairs. Keep `candidate_edges` separate from significant edges. Resonance depth v2 scores cannot be compared with 4.2.0 scores. Handle exceptions where `analyze_system` previously returned an empty dictionary. Invalid settings now raise errors. For Jupyter and seaborn, install the `notebooks` extra. [Full migration notes](CHANGELOG.md#upgrading-from-420)

```bash
python -m pip install "drr-framework>=4.3.0"
drr-reproduce --no-artifacts
```

Look for `detected_frequency_hz: 12.5`, `expected_edge_detected: true` and `expected_lag_samples: 2`. The generator injects that lag from `dim_0` to `dim_1` alongside an independent distractor. Run `drr-reproduce --output-dir results/reproduction` to save the summary. [Reproduction guide](docs/reproducibility.md)

**Checking a timing regression?** Run `drr-delay --demo steady --subject bench-02 --max-delay-us 3000 --out drr-reviews/steady` after installation. Open `drr-reviews/steady/index.html` to inspect waveforms and align each response by its measured lag. [Try a delayed response or use your own paired capture](docs/delay-review.md).

### 3. Analyze your own data

Point `drr-analyze` at a CSV. To follow along, save [this sample recording](https://raw.githubusercontent.com/topherchris420/dynamic-resonance-rooting/main/data/raw/coupled_oscillator_sample.csv) first:

```bash
drr-analyze coupled_oscillator_sample.csv
```

It says what it read from the file, then what it found:

```text
Read from the file:
  Signals: dim_0, dim_1, dim_2
  Clock:   time_seconds, 200 Hz

Analyzed 800 rows.

Dominant frequency:
  dim_0  12.5 Hz  (resonance depth 0.9596)
  dim_1  12.5 Hz  (resonance depth 0.9565)
  dim_2  85.75 Hz  (resonance depth 0.1017)

Lead-lag edges passing the test at alpha = 0.05:
  dim_0 -> dim_1  lag 2 samples (0.01 s), adjusted p = 0.01
  DRR searches delays of one sample or more, so slow signals that move at the same moment can also pass with a short lag.

Report:       drr-results/coupled_oscillator_sample/report.md
Full results: drr-results/coupled_oscillator_sample/analysis.json
```

**Your CSV needs:** a header row; comma separators; at least 32 rows; finite numbers in every signal column; and a constant sampling rate. DRR reads the rate from an evenly spaced time column in seconds. Without one, pass `--sampling-rate` in samples per second. Use `--columns` to choose the signals yourself, and `--max-lag` to search longer delays. Rows are never dropped, sorted or filled in. If something doesn't fit, the error says what and how to fix it. Run `drr-analyze --help` for every option.

**Reading the results:**

- **Dominant frequency** is the strongest rhythm in each signal.
- **Resonance depth** runs from 0 to 1 and describes how strong and persistent that rhythm is. It is not a significance test.
- **A lead–lag edge** such as `dim_0 -> dim_1, lag 2` means changes in `dim_0` tend to appear in `dim_1` two samples later, with a score that passed the chosen test. This is an association. The [circular-shift test](docs/circular-calibration.md) requires joint invariance under independent rotations of the analyzed columns. Stationarity alone is insufficient. Trending series such as raw prices usually need `--difference` first.
- **An edge in both directions**, or a missing edge you expected, can come from each signal's own memory or rhythm. Add `--rooting-method whitened_correlation`, which filters each target's own memory out of both series before testing. [How it works and how it was tested](docs/whitened-rooting.md)

Each run writes `report.md` for reading and `analysis.json` with the input checksum, parameters, seed and dependency versions, so anyone can repeat it. Use a new output directory each time. [CSV guide](docs/user-guide.md#analyze-a-csv) · [Limitations](DRR_LIMITATIONS.md)

**Does the lead change during the recording?** Add `--timeline-step 128` to the example above. DRR advances a 256-sample window by 128 samples and reports the strongest pair, its delay, and how the pattern of scores changes. These [window comparisons](docs/user-guide.md#track-the-lead-over-time) are descriptive. Significance tests still apply to the whole recording only.

### 4. Use the Python API

<details>
<summary><strong>Show the Python example</strong></summary>

The synthetic generator also works with the Python API.

```python
from drr_framework import DynamicResonanceRooting, generate_coupled_oscillator

_, data = generate_coupled_oscillator(random_state=42)
result = DynamicResonanceRooting(tau=2, sampling_rate=200).analyze_system(
    data,
    multivariate=True,
    window_size=256,
    state_space=False,
    rooting_max_lag=4,
    rooting_n_surrogates=25,
    rooting_random_state=42,
)

print("Dominant frequency (Hz):", result["resonances"]["dim_0"]["dominant_freq"])
print("Resonance depths:", result["resonance_depths"])
for edge in result["rooting_analysis"]["significant_edges"]:
    print(edge["source"], "→", edge["target"], "lag:", edge["lag"])
```

Here, `candidate_edges` holds the exploratory results and `significant_edges` holds those that passed the chosen surrogate test and correction. The 25-surrogate budget is for this small demonstration.

</details>

[Python API reference](docs/api.md)

<a id="what-it-does"></a>
<a id="a-rhythm-is-not-yet-a-reason"></a>

## What the evidence says

| Question | Observed result | Evidence |
| --- | --- | --- |
| How often does rooting find structure in independent noise? | The historical separated-shift test was near its nominal false-alarm rate on most tested stationary long-memory processes; one run measured 29/400 at AR(1) 0.97 and 34/400 at fGn H = 0.90. Every tested null failed on random walks. | [Current calibration](docs/circular-calibration.md) · [Historical calibration](DRR_BENCHMARKS.md) · [Dependent-noise study](docs/MATH_RESEARCH.md) · [Whitened-rooting study](docs/whitened-rooting.md#what-failed-and-what-remains-open) |
| Does filtering out each signal's own memory fix lead–lag under memory? | In the historical separated-shift study with AR(1) 0.95 memory on every channel, whitened correlation recovered a planted edge in 200/200 paired trials and lagged correlation in 39/200, which also reported the reverse edge in 24/200. On independent random walks, false alarms fell from 96/400 to 27/400. 6 of 7 preregistered hypotheses were supported; the gain at the weakest coupling was not significant. Lagged correlation stays the default. | [Whitened rooting](docs/whitened-rooting.md) · [Result artifact](results/expected/whitened_rooting_study.json) |
| Can estimators recover a planted lag from two signals with matched individual spectra? | At 25% linkage with 512 clean samples, blind lag recovery under common calibration was 8/96 for DRR transfer entropy and 92/96 for cross-correlation. On a binary transition fixture, DRR and a transition-specific correlation both recovered 96/96. | [Methods and comparisons](docs/phase-linkage-comparison.md) · [Notebook](notebooks/Phase_Linkage_Comparison.ipynb) |
| Does the framework reproduce its original findings? | A fresh implementation recovered all 12 preregistered findings. A separate long-run reverse-correlation check missed its tolerance. | [Manuscript](paper/drr-v3/main.pdf) · [Reconstruction and replay](results/expected/v3_reconstruction/README.md#replay-the-registered-study) |
| Did the UCI hydraulic valve test pass? | **Supported on this rig.** The paired configuration-bootstrap 95% interval for the macro-F1 gain was +0.0309 to +0.1835. | [Benchmark report](experiments/hydraulic_holdout/REPORT.md) · [Frozen replay](experiments/hydraulic_holdout/README.md#run) |
| Did the external NOAA wind-series test pass? | **Not supported.** The full DRR detector exceeded the registered false-alarm tolerance on the QBO holdout. | [External evidence](docs/external-evidence.md) · [Result artifact](results/expected/qbo_structural_change_benchmark.json) |

**Review the claim, not just the number.** The [Proof Room evidence guide](docs/evidence-review.md) provides four small logic investigations, a runnable Lean companion and a checklist for distinguishing conjectures, proofs, numerical evidence and formally verified statements. It does not formalize DRR or alter any measured result.

<a id="how-the-pieces-fit"></a>

The core estimates spectra, resonance depth and directed lag relationships. The validation substrate tests those operators against known answers and counterexamples. Domain adapters apply them to particular data and carry their own evidence. [Architecture](docs/architecture.md) · [Paired robustness benchmarks](docs/ROBUSTNESS_BENCHMARK.md) · [Limitations](DRR_LIMITATIONS.md)

## Two holdouts, two outcomes

| Test | What happened | Inspect or replay |
| --- | --- | --- |
| **Hydraulic valve classification** | Adding DRR to conventional features raised macro-F1 from **0.7974 to 0.8972** on 497 held-out cycles across 28 operating configurations. The gain met the study’s preset criterion. | [Results](experiments/hydraulic_holdout/REPORT.md) · [Replay](experiments/hydraulic_holdout/README.md#run) |
| **BTC and ETH return forecasts** | Adding DRR to ridge regression reduced mean squared error by about **0.08%** on 1,096 held-out entry dates. The protocol required at least **1%** against every baseline. **Not supported.** | [Results](results/expected/financial_holdout/report.md) · [Replay](#replay-the-financial-holdout) |

All 756 potentially transient hydraulic cycles had the optimal valve setting. In a **retrospective stable-only refit** on the same rig and frozen partitions, adding DRR raised macro-F1 from **0.7945 to 0.9117** on 280 stable holdout cycles. Cycle and equal-configuration weighting gave the same gain, **+0.1172** (paired 95% interval **+0.0431 to +0.2060**). Depth alone scored **0.9713**. Adding rooting alone to conventional features gave no clear gain. Independent validation on fresh acquisitions remains open. [Stable-only results and replay](experiments/hydraulic_stable/README.md)

A [follow-up on feature and model choice](experiments/hydraulic_depth_controls/) found that matching both the 70-column pool and Extra Trees split budget narrowed the original gap. A stronger, selected spectral baseline scored **0.9892** vs **0.9713** for depth at the same nominal split budget. This was the same reused holdout, not independent validation or evidence of a unique resonance mechanism. [Related work: temporal fault-detection approaches and their limits](paper/related-work-temporal-diagnostics.md).

**[Run the standalone quantitative research demo](examples/quant_research_demo/)** to audit a rebalance, catch a deliberately leaky feature, and compare two models on 617 held-out synthetic dates. It runs independently with Python, NumPy and pandas. It is a reproducible example, not evidence of market performance.

## Can DRR tell when a market signal deserves weight?

The [alpha validation and decay study](experiments/alpha_validation/) compares whitened lead–lag rankings, signal persistence and a fixed rule for switching signals across 30 U.S. industries. In the 2000–2025 historical replay, the adaptive portfolio compounded at **7.98% per year** after modeled costs. Its estimated six-factor annual alpha was **−2.43%** (95% interval **−6.36% to +1.50%**). It fell short of the registered comparisons. The [January 2027 forecast and signed timestamp](experiments/alpha_validation/forecasts/2027-01.json) open a separate 60-month prospective record.

A [perpetual-futures follow-up](experiments/perp_alpha/) asked whether any forward record could show significant alpha after costs. The 60-month industry record has about **11%** power if true alpha is 2% a year. The follow-up therefore registered a daily, market-neutral crypto book with a sequential net-profit test. Its daily loss limit is unverified, so the [forward grader](experiments/perp_alpha/forward_validity.md) reports diagnostic crossings only. Its validation-selected candidate, funding carry plus DRR lead–lag scores, returned **−2.3% per year** net on the 2024–2026 holdout. Its three-factor alpha was **−4.3%** (95% interval **−16.4% to +7.8%**), and adding DRR significantly reduced returns. No forward record was started.

A [five-stock Nasdaq quote replay](experiments/quote_imbalance/) tested whether DRR could identify moves large enough to cross the bid/ask spread and pay fees. Neither candidate nor baseline traded in 5,250 held-out decisions. Both studies publish unfavorable outcomes alongside their replay commands.

## The financial holdout

The forecast target was the one-day open-to-open return on BTCUSDT and ETHUSDT. A signal computed after the close on day *t* could enter at the open on *t+2* and exit at the open on *t+3*. That intervening day keeps the simulated trade from filling at the same instant the last input becomes available.

| Forecast on the 2023–2025 holdout | Mean squared error ↓ |
| --- | ---: |
| Always predict zero return | 0.00084675 |
| Ridge regression | 0.00084450 |
| Ridge regression with DRR features | 0.00084385 |

The three rows isolate the comparison with zero and the contribution of DRR to the same model. The full report includes all five forecast baselines, both DRR candidates, ablations and cost scenarios. At 7-, 30- and 90-day bootstrap block lengths, the Holm-adjusted *p*-value for ridge with DRR versus plain ridge was **1.00**. The long/cash portfolio earned a positive simulated return even at 30 bps one-way cost. It still missed the forecast and significance requirements. [Full results and decision criteria](results/expected/financial_holdout/report.md)

**How the test was locked.** Development used 2018–2020. Validation on 2021–2022 selected the model by forecast error. During 2023–2025, quarterly refits could use earlier outcomes only after their labels matured and cleared a seven-day gap. The procedure kept both assets together when resampling dates and adjusted for 14 registered comparisons at each block length. The historical snapshot covers two retrospectively chosen assets on one exchange. The execution model uses daily opens and hypothetical costs. [Protocol](experiments/financial_holdout/protocol.json) · [Amendments](experiments/financial_holdout/amendments.md) · [Validation trials](experiments/financial_holdout/selection/trials.json) · [Frozen selection](experiments/financial_holdout/selection/selection.json)

### Replay the financial holdout

From a checkout, use Python 3.12 and the study's pinned numerical dependencies. The market snapshot is included. These commands write to a fresh temporary directory, repeat model selection, then verify the holdout summary against the published result.

```bash
python -m pip install -e ".[dev]" -c experiments/financial_holdout/requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
run_dir=$(mktemp -d)
python scripts/run_financial_holdout.py select \
  --output-dir "$run_dir/selection" \
  --verify-against experiments/financial_holdout/selection
python scripts/run_financial_holdout.py evaluate \
  --selection-dir "$run_dir/selection" --output-dir "$run_dir/holdout" \
  --verify-against results/expected/financial_holdout
```

A matching evaluation reports `NOT SUPPORTED` and prints `Numerical replay matches the published artifact.` To audit individual decisions, the prediction ledger includes feature, entry and exit dates. The portfolio ledger records exposure, turnover and costs. [Published ledgers](results/expected/financial_holdout/) · [Replay guide and data provenance](docs/financial-holdout.md)

## Where the signal breaks down

**Sign reversals.** In 96 held-out simulated reversals, DRR's mean penalized detection delay was **207.79 observations**, versus **49.79** for signed lag correlation. Early alarms and misses each cost 256 observations. DRR's rooting features use absolute correlation, so a reversal can preserve the magnitude they track. DRR detected abrupt losses and gradual weakening faster on average, but the overall comparison failed its registered criteria, including false-alarm comparability. On a separate hourly market sample, DRR warned at just 2 of 531 eligible timestamps, below the minimum of 20 for an association interval. [Study design](docs/lead-lag-breakdown.md) · [All detector outcomes](results/expected/lead_lag_breakdown/report.md)

**Independent random walks.** An exploratory follow-up applied three transformations to the same 400 sets of independent Gaussian walks. At a nominal 5% family-wise threshold, DRR reported at least one false edge in **105/400** trials on raw levels, **55/400** after a 64-term fractional difference of order 0.5, and **23/400** after first differencing. The study retained first differences as the baseline for integrated paths. The experiment measured false alarms on synthetic data. [Post-mortem and research decision](docs/quant-research-postmortem.md) · [Counts, seeds and intervals](results/expected/walk_preprocessing.json)

## Inside the walk-forward backtester

Two tests from the Quant Lab audit show how an apparently plausible backtest can go wrong.

- **What did it cost to hold equal weights?** The old ledger reported zero turnover at all 66 monthly rebalances on a synthetic five-asset portfolio. With weights allowed to drift between trades, restoring equal weights required 2.31% mean turnover per rebalance after the initial buy-in. The corrected ledger is checked against both the holdout implementation and an independent ledger denominated in currency. [Accounting code](src/drr_framework/finance/accounting.py) · [Audit and measurements](docs/quant-lab-correctness-audit.md)
- **Can tomorrow change yesterday's positions?** A regression test rewrites market data after a cutoff. Earlier outputs, including positions, turnover and net returns, must stay bit-identical, and at least one later output must respond. A deliberately centered rolling window demonstrates that the check can catch lookahead. [Leakage checks](src/drr_framework/finance/validation/leakage.py) · [Regression tests](tests/test_quant_correctness.py)

<a id="reading-map"></a>

## Choose a workflow

| Area | Entry point |
| --- | --- |
| Quantitative research and portfolio monitoring | [Offline Quant Lab](docs/quant-research.md) · [Supervisory monitoring demo](docs/lfbo-workbench.md) |
| Live streams and event-driven features | [Real-time DRR](docs/api.md#realtimedrr) · [Rust event engine](event-engine/README.md) |
| Oscillators, sensing and state estimation | [Physics lab](examples/physics_lab.py) · [Sensing examples](docs/examples.md) · [State-space lab](examples/state_space_lab.py) |
| Competing explanations and measurements at different scales | [Competing Hypothesis Engine](docs/competing-hypotheses.md) · [Scope resolution](docs/scope-resolution.md) |
| Experimental mathematics | [Phase and harmonic coupling](docs/resonance-math-report.md) · [Mellin hidden-mode recovery](docs/mellin-recovery-benchmark.md) |
| Lead–lag between signals with strong memory or rhythm | [Whitened rooting](docs/whitened-rooting.md) · [Live lab comparison](https://dynamic-resonance-rooting.vercel.app/#lab) |

## Installation and development

To change DRR or replay its studies, clone the repository and install the development extra. The optional `quant-data`, `quant-risk`, `quant-ml` and `quant-validation` extras install individual adapters. [Developer guide](docs/developer-guide.md) · [Dependencies and extras](pyproject.toml) · [CI](https://github.com/topherchris420/dynamic-resonance-rooting/actions/workflows/python-app.yml)

```bash
git clone https://github.com/topherchris420/dynamic-resonance-rooting.git
cd dynamic-resonance-rooting
python -m pip install -e ".[dev]"
python -m pytest
python -m compileall src examples scripts tests
python -m ruff check .
python -m black --check .
```

<a id="cite-and-contribute"></a>

## Contribute

Reproducible counterexamples are welcome. Include the data or generator, seed, estimator, comparison method and observed failure so someone else can test the same claim. [Contribution guide](CONTRIBUTING.md) · [Open issues](https://github.com/topherchris420/dynamic-resonance-rooting/issues) · [Code of conduct](CODE_OF_CONDUCT.md) · [Security reporting](SECURITY.md)

## Cite and credit

Created by **Christopher Woodyard, Vers3Dynamics**. Cite the software version or commit used in your analysis. The software is MIT-licensed. The financial holdout's market data and derived results have separate non-commercial terms. [Citation](CITATION.cff) · [Software license](LICENSE) · [Financial dataset and results license](experiments/financial_holdout/DATA_LICENSE.md)
