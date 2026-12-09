# Expected Outputs

This directory contains compact expected outputs for examples and smoke-test
workflows. They are intentionally small so reviewers can compare a fresh run
against committed reference artifacts without downloading external data.

`qbo_structural_change_benchmark.json` is the preregistered external comparison
on the vendored NOAA CPC QBO snapshots. The Markdown file beside it is rendered
from that JSON. Regenerate both with
`python scripts/run_structural_change_benchmark.py --output-dir results/expected`.

`rooting_calibration_study.json` is the Monte Carlo calibration of the rooting
test and the resonance-depth score on simulated systems with a known truth.
Regenerate it and its Markdown companion with
`python scripts/run_calibration_study.py --output-dir results/expected`.

`dependent_noise_null_study.json` is the preregistered null-model study: the
family-wise error of the circular-shift, phase-randomization, and permutation
nulls on fractional Gaussian noise, GARCH(1,1) noise, and random walks, with
the power to recover a known edge under long memory and the outcome of each
hypothesis fixed before the run. Regenerate it and its Markdown companion with
`python scripts/run_dependent_noise_study.py --output-dir results/expected`.

`whitened_rooting_study.json` is the preregistered paired study DRR-WR-001 of
whitened against lagged correlation for directed rooting. It records false
alarms on independent channels with memory, volatility clustering and random
walks; recovery of a planted edge as memory grows and as the link weakens; the
landing-page lab presets; and seven hypotheses fixed before the run. Each trial
runs both statistics on the same data with the same surrogates. Regenerate it
and its Markdown companion with
`python scripts/run_whitened_rooting_study.py --output-dir results/expected --workers 4`.
See [the statistic and the results](../../docs/whitened-rooting.md).

`null_calibration_tuning.json` and `null_calibration_study.json` are the
preregistered calibration of the Quant Lab's dependence-aware tests: false
alarms, Wilson intervals and power of the circular rotation, non-wrapping
truncated time shift, block bootstrap and block-t tests across persistence,
sample size, overlapping horizons and volatility regimes. The first file holds
the tuning chosen on calibration seeds; the second every reported number, from
evaluation seeds. Regenerate them and the Markdown companion with
`python scripts/run_null_calibration_study.py calibrate --workers 4`, then
`evaluate` and `report`. See [the design and results](../../docs/null-calibration-study.md).

`resonance_math_benchmark.json` is the preregistered phase and harmonic
benchmark: false-relationship and detection rates of DRR rooting, conventional
baselines, the experimental phase-synchrony test and its ablations on held-out
simulated channel pairs, one character per trial, with nine hypotheses fixed
before the held-out run. Regenerate it and its Markdown companion with
`python scripts/run_resonance_math_benchmark.py --output-dir results/expected --workers 4`.

`mellin_recovery/` is the preregistered DRR-Mellin hidden-mode recovery
benchmark: how often the DRR-Mellin scan, `log_spectrum`, Lomb-Scargle in
ln x, periodogram-initialized NLS and ESPRIT recover an off-grid log-periodic
mode under white, scale-proportional and Student-t noise, one character per
trial, with five hypotheses fixed before the held-out run. Replay it into a
fresh directory and compare every trial with
`python scripts/run_mellin_recovery_benchmark.py --workers 4 --output-dir /tmp/mellin-recovery --verify-against results/expected/mellin_recovery`.
See [the protocol and interpretation](../../docs/mellin-recovery-benchmark.md).

`robustness-benchmark/` retains the fixed exploratory comparison of DRR rooting
with raw and AR(1)-residual correlation baselines. It contains the pre-execution
protocol, independent calibration maxima, all trial/window decisions, a rendered
report, and PNG/SVG figures. It covers a memory/coupling grid and paired coupling
onset, offset and reversal cases. Reproduce into a **fresh** directory with
`python scripts/run_robustness_benchmark.py --output-dir results/robustness-full`.
See [the design and interpretation limits](../../docs/ROBUSTNESS_BENCHMARK.md).

`planted_phase_challenge.json` records the seeded, magnitude-matched
positive and independent control trials for the opt-in hypothesis engine.
See [design, results, and replay instructions](../../docs/planted-phase-challenge.md).

`circular_surrogates_benchmark.json` records the circular-shift surrogate engine
against the frozen per-surrogate arithmetic: end-to-end `RootingAnalyzer`
timings, peak traced memory, exact rechecks and whether every p-value and edge
is identical, plus a comparison of ways to build the circular cross-correlation
table, with errors against an extended-precision reference. Timings depend on
the machine; the identity flags and error magnitudes should not. Regenerate it
with
`OMP_NUM_THREADS=1 python scripts/benchmark_circular_surrogates.py --output results/expected/circular_surrogates_benchmark.json`.
See [the identity, error model and results](../../docs/circular-surrogates.md).
