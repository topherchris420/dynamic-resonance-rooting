# Dynamic Resonance Rooting

Dynamic Resonance Rooting (DRR) is a Python framework for measuring which frequencies persist in time series and which signals tend to lead others. Its benchmarks ask a practical question: **when does that structure improve predictions on data the model hasn’t seen?**

[Try the browser lab](https://dynamic-resonance-rooting.vercel.app/#lab) · [Run the Python quick start](#quick-start) · [Read the paper](paper/drr-v3/main.pdf)

## Two holdouts, two outcomes

| Test | What happened | Inspect or replay |
| --- | --- | --- |
| **Hydraulic valve classification** | Adding DRR to conventional features raised macro-F1 from **0.7974 to 0.8972** on 497 held-out cycles across 28 operating configurations. The gain met the study’s preset criterion. | [Results](experiments/hydraulic_holdout/REPORT.md) · [Replay](experiments/hydraulic_holdout/README.md#run) |
| **BTC and ETH return forecasts** | Adding DRR to ridge regression reduced mean squared error by about **0.08%** on 1,096 held-out entry dates. The protocol required at least **1%** against every baseline. **Not supported.** | [Results](results/expected/financial_holdout/report.md) · [Replay](#replay-the-financial-holdout) |

All 756 potentially transient hydraulic cycles had the optimal valve setting. In a **retrospective stable-only refit** on the same rig and frozen partitions, adding DRR raised macro-F1 from **0.7945 to 0.9117** on 280 stable holdout cycles. Cycle and equal-configuration weighting gave the same gain, **+0.1172** (paired 95% interval **+0.0431 to +0.2060**). Depth alone scored **0.9713**. Adding rooting alone to conventional features gave no clear gain. Independent validation on fresh acquisitions remains open. [Stable-only results and replay](experiments/hydraulic_stable/README.md)

A [follow-up on feature and model choice](experiments/hydraulic_depth_controls/) found that matching both the 70-column pool and Extra Trees split budget narrowed the original gap. A stronger, selected spectral baseline scored **0.9892** vs **0.9713** for depth at the same nominal split budget. This was the same reused holdout, not independent validation or evidence of a unique resonance mechanism.

**[Run the standalone quantitative research demo](examples/quant_research_demo/)** to audit a rebalance, catch a deliberately leaky feature, and compare two models on 617 held-out synthetic dates. It runs independently with Python, NumPy and pandas. It is a reproducible example, not evidence of market performance.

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

## Quick start

For a smaller first run, install the base package (Python 3.8+) and analyze a seeded oscillator with a known answer.

```bash
git clone https://github.com/topherchris420/dynamic-resonance-rooting.git
cd dynamic-resonance-rooting
python -m pip install -e .
drr-reproduce --no-artifacts
```

Look for `detected_frequency_hz: 12.5`, `expected_edge_detected: true` and `expected_lag_samples: 2`. The generator injects that lag from `dim_0` to `dim_1` alongside an independent distractor. Run `drr-reproduce --output-dir results/reproduction` to save the summary. [Reproduction guide](docs/reproducibility.md) · [Python API](docs/api.md)

<details>
<summary><strong>Use the Python API</strong></summary>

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


### Analyze your own data

```bash
drr-analyze data/raw/coupled_oscillator_sample.csv \
  --columns dim_0 dim_1 dim_2 --sampling-rate 200 \
  --time-column time_seconds --output-dir results/my-first-analysis
```

Use a fresh output directory. The CLI writes a Markdown report and a JSON record with the input checksum, parameters, seed, dependency versions and null assumption. Timestamps must be uniformly spaced. By default, the CLI uses 99 circular shifts and max-statistic correction. A significant edge measures a lead–lag association under that null. Its interpretation depends on whether the stationarity assumption fits the data. [CSV guide](docs/user-guide.md#analyze-a-csv)

<a id="what-it-does"></a>
<a id="a-rhythm-is-not-yet-a-reason"></a>

## What the evidence says

| Question | Observed result | Evidence |
| --- | --- | --- |
| How often does rooting find structure in independent noise? | The default circular-shift test was near its nominal false-alarm rate on the tested stationary long-memory processes. Every tested null failed on random walks. | [Calibration](DRR_BENCHMARKS.md) · [Dependent-noise study](docs/MATH_RESEARCH.md) |
| Can estimators recover a planted lag from two signals with matched individual spectra? | At 25% linkage with 512 clean samples, blind lag recovery under common calibration was 8/96 for DRR transfer entropy and 92/96 for cross-correlation. On a binary transition fixture, DRR and a transition-specific correlation both recovered 96/96. | [Methods and comparisons](docs/phase-linkage-comparison.md) · [Notebook](notebooks/Phase_Linkage_Comparison.ipynb) |
| Does the framework reproduce its original findings? | A fresh implementation recovered all 12 preregistered findings. A separate long-run reverse-correlation check missed its tolerance. | [Manuscript](paper/drr-v3/main.pdf) · [Reconstruction and replay](results/expected/v3_reconstruction/README.md#replay-the-registered-study) |
| Did the UCI hydraulic valve test pass? | **Supported on this rig.** The paired configuration-bootstrap 95% interval for the macro-F1 gain was +0.0309 to +0.1835. | [Benchmark report](experiments/hydraulic_holdout/REPORT.md) · [Frozen replay](experiments/hydraulic_holdout/README.md#run) |
| Did the external NOAA wind-series test pass? | **Not supported.** The full DRR detector exceeded the registered false-alarm tolerance on the QBO holdout. | [External evidence](docs/external-evidence.md) · [Result artifact](results/expected/qbo_structural_change_benchmark.json) |

<a id="how-the-pieces-fit"></a>

The core estimates spectra, resonance depth and directed lag relationships. The validation substrate tests those operators against known answers and counterexamples. Domain adapters apply them to particular data and carry their own evidence. [Architecture](docs/architecture.md) · [Paired robustness benchmarks](docs/ROBUSTNESS_BENCHMARK.md) · [Limitations](DRR_LIMITATIONS.md)

## Live lab

Change the delay, add noise or cut the coupling between two simulated signals. Compare the estimated graph with the ground truth after each window. Select **Save window JSON** to keep the samples, settings, surrogate seed and outputs. [Open the interactive lab](https://dynamic-resonance-rooting.vercel.app/#lab)

<details>
<summary>Run the lab locally or replay a saved window</summary>

From the repository root, run `python -m http.server 8000 --bind 127.0.0.1` and visit [the local lab](http://127.0.0.1:8000/#lab). With Node.js installed, replay a saved window with `node scripts/replay_browser_window.cjs ~/Downloads/drr-window-1.json`. A match reports `"reproduced": true`. [Browser engine](assets/web-demo/drr-engine.js) · [Python parity tests](tests/test_web_engine_parity.py)

</details>

<a id="reading-map"></a>

## Choose a workflow

| Area | Entry point |
| --- | --- |
| Quantitative research and portfolio monitoring | [Offline Quant Lab](docs/quant-research.md) · [Supervisory monitoring demo](docs/lfbo-workbench.md) |
| Oscillators, sensing and state estimation | [Physics lab](examples/physics_lab.py) · [Sensing examples](docs/examples.md) · [State-space lab](examples/state_space_lab.py) |
| Competing explanations and measurements at different scales | [Competing Hypothesis Engine](docs/competing-hypotheses.md) · [Scope resolution](docs/scope-resolution.md) |
| Experimental mathematics | [Phase and harmonic coupling](docs/resonance-math-report.md) · [Mellin hidden-mode recovery](docs/mellin-recovery-benchmark.md) |

<a id="film"></a>
<a id="film-the-mathematics-of-where"></a>

<details>
<summary>Project film · The Mathematics of Where</summary>

[![Play The Mathematics of Where, a one-minute introduction to the project](assets/film/the-mathematics-of-where-poster.jpg)](https://dynamic-resonance-rooting.vercel.app/assets/film/the-mathematics-of-where-60s.mp4)

[Watch with sound](https://dynamic-resonance-rooting.vercel.app/assets/film/the-mathematics-of-where-60s.mp4) · [Repository copy](assets/film/the-mathematics-of-where-60s.mp4)

</details>

## Installation and development

Install the development extra to run the project checks. The optional `quant-data`, `quant-risk`, `quant-ml` and `quant-validation` extras install individual adapters. [Developer guide](docs/developer-guide.md) · [Dependencies and extras](pyproject.toml) · [CI](https://github.com/topherchris420/dynamic-resonance-rooting/actions/workflows/python-app.yml)

```bash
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
