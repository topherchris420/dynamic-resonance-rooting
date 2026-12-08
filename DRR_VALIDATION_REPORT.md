# DRR validation report

This is the review memo for the evidence in this repository. It states what is
measured, where the measurement lives, and what the measurement does and does
not support. The machine-readable records are
[`results/expected/rooting_calibration_study.json`](results/expected/rooting_calibration_study.json),
the preregistered null-model study
[`results/expected/dependent_noise_null_study.json`](results/expected/dependent_noise_null_study.json),
the preregistered paired study of whitened against lagged correlation
[`results/expected/whitened_rooting_study.json`](results/expected/whitened_rooting_study.json),
the preregistered phase and harmonic benchmark
[`results/expected/resonance_math_benchmark.json`](results/expected/resonance_math_benchmark.json),
and the preregistered
[`results/expected/qbo_structural_change_benchmark.json`](results/expected/qbo_structural_change_benchmark.json),
whose reviewed `claim_status` is `not_supported`. The tables are in
[`DRR_BENCHMARKS.md`](DRR_BENCHMARKS.md).

## Research question

What does DRR demonstrate that conventional analytics do not, and how strong is
the evidence?

## Short answer

- **The operators do what their definitions say.** Specification tests,
  invariance properties, and a JavaScript port that reproduces the Python
  results to 1e-9 check the implementation, not usefulness.
- **The rooting test is calibrated.** On independent series its family-wise
  false-alarm rate stays near the nominal 5% from white noise to AR(1) at 0.97,
  and it recovers a 0.3 lead–lag coupling almost every time at 512 samples.
- **Its null assumptions are named and measured.** Six hypotheses fixed
  before the run were all supported: the circular-shift and phase-randomization
  nulls hold near 5% on fractional Gaussian noise through Hurst 0.95 and on
  GARCH(1,1) noise, the permutation null reaches 0.80 under long memory, and
  every null fails on a random walk (0.27–0.89), the boundary the stationarity
  assumption predicts.
- **Phase mathematics helps where rooting is blind, not where it is strong.**
  On held-out simulations an experimental `n:m` phase test stayed near 5% on
  every stationary unrelated condition and detected 1:2 and 2:3 coupling in
  28.0–35.5% of pairs, where rooting detected 2.5–5.0%. It was weaker than rooting
  for 1:1 coupling (0.26 against 0.44 on average), a preregistered hypothesis
  that was not supported. The same study found DRR rooting inflated on
  coherent oscillators (0.145).
- **Resonance depth is descriptive.** It separates a clear tone from white
  noise. It does not separate red noise from a weak resonance, and it is carried
  almost entirely by the power spectrum.
- **The one external test did not support the claim.** On NOAA stratospheric
  wind data, full DRR's holdout false-alarm rate was 0.272 against a
  preregistered 0.05. Nothing in this repository yet shows DRR adding
  information over conventional detectors on real data.

## 1. Implementation checks

| Property | Test |
| --- | --- |
| Depth is unchanged when the time unit changes (Hz ↔ cycles per month) | `tests/test_depth_invariants.py` |
| A clean tone scores the same wherever it falls on the FFT grid | `tests/test_depth_invariants.py` |
| Depth ignores gain and offset | `tests/test_depth_invariants.py` |
| Circular-shift surrogates are uniform over every valid shift configuration | `tests/test_calibration_study.py` |
| Phase-randomized surrogates keep each series' periodogram and mean exactly and destroy alignment between series | `tests/test_dependent_noise_study.py` |
| Simulated fractional Gaussian noise has the fGn autocovariance at every tested Hurst exponent, and its circulant embedding is a valid covariance | `tests/test_dependent_noise_study.py` |
| Hypothesis outcomes in the committed null study recompute from its rows | `tests/test_dependent_noise_study.py` |
| Committed reproduction and quickstart outputs match a fresh run | `tests/test_depth_invariants.py` |
| The browser engine matches the Python operators | `tests/test_web_engine_parity.py` |
| The preregistered artifact matches a fresh run and its own decision rule | `tests/test_structural_change_benchmark.py` |

## 2. Calibration (simulation with a known truth)

Measured by `python scripts/run_calibration_study.py`. Section numbers refer to
[`DRR_BENCHMARKS.md`](DRR_BENCHMARKS.md).

- **Size (§1).** Circular-shift family-wise error is 0.040–0.062 across AR(1)
  coefficients 0 to 0.97. The permutation null reaches 0.973 at 0.97 and is
  valid only for serially independent data.
- **Power (§2).** At 512 samples and lag 2, the exact edge is recovered in
  66% of trials at coupling 0.2 and 99.5% at 0.3.
- **Memory (§2).** When every channel is AR(1) at 0.9, the same 0.3 coupling
  is recovered in 38% of trials, and a reverse edge (the target appearing to
  lead its source) is reported in 15.5%. This is the documented boundary
  between lead–lag and causation.
- **Depth reference (§3).** White noise has a median depth of 0.14. AR(1) noise
  at 0.9 has 0.45, above a tone at −9 dB (0.36).

## 3. Null-model assumptions under long memory

Measured by `python scripts/run_dependent_noise_study.py` and tabulated in
[`DRR_BENCHMARKS.md`](DRR_BENCHMARKS.md) §5; the protocol and hypotheses are in
[`docs/MATH_RESEARCH.md`](docs/MATH_RESEARCH.md).

- **Stationary processes.** Circular-shift family-wise error is 0.048–0.060 on
  fractional Gaussian noise from H = 0.50 to 0.95 and 0.055 on GARCH(1,1).
  Phase randomization is 0.043–0.062 on the same rows.
- **Permutation.** Inflated at every long-memory level: 0.158, 0.573, 0.797 at
  H = 0.70, 0.85, 0.95. Valid only for white noise.
- **Random walk.** Every null fails: 0.282, 0.273, 0.885. Nonstationary series
  must be differenced or detrended before rooting.
- **Power.** The lag-2 edge at coupling 0.3 is recovered in 100% of trials at
  H = 0.50 and 50% at H = 0.95, with spurious edges rising to 13.5%.

## 3b. Phase and harmonic mathematics

Measured by `python scripts/run_resonance_math_benchmark.py` and tabulated in
[`DRR_BENCHMARKS.md`](DRR_BENCHMARKS.md) §6; the definitions, proofs and full
report are in [`docs/mathematical-extensions.md`](docs/mathematical-extensions.md)
and [`docs/resonance-math-report.md`](docs/resonance-math-report.md). Nine
hypotheses were committed with their fingerprint before the held-out run.

- **Size.** The phase test held 0.003–0.058 on all nine stationary unrelated
  held-out conditions, including a phase-randomized negative control.
- **Harmonic coupling.** Detected in 35.5% (1:2) and 28.0% (2:3) of pairs
  against 5.0% and 2.5% for rooting; the ratio search carries the gain.
- **1:1 coupling.** Mean detection 0.263 against 0.441 for rooting: not
  supported. The Bonferroni union of both tests did not improve on rooting.
- **Existing rooting.** Inflated on coherent oscillators (0.145), on a common
  jittered clock (0.072) and on a shared amplitude trend (0.150).
- **Gate.** Abstained on all random walks and 88.5% of shared sweeps, and on
  0.5–9% of stationary pairs; it does not see amplitude trends.

## 4. Placebo checks, corrected

`drr_framework.sensitivity_tests.run_placebo_and_null_tests` now uses a valid
Fourier surrogate. The surrogate is real-valued, keeps the power spectrum
exactly, and randomizes the phases. The earlier version drew phases without
Hermitian symmetry, kept only the real part of the result, and reported the
surrogate's own depth under the name `depth_reduction_from_shuffle`.

| Earlier statement | Measured now |
| --- | --- |
| "In pure Gaussian i.i.d. noise, DRR returns $D_R < 0.25$ with 0 false positive edges." | Depth of white noise has median 0.14 and 95th percentile 0.23, so it holds for the v2 score. Before the unit fix it failed at low sampling rates (mean 0.37 at 1 Hz). False edges occur at about the nominal 5% rate, as a calibrated test must. The claim of zero was never a property of the test. |
| "Phase-shuffled signals show a significant drop in phase coherence, confirming that $D_R$ isolates phase organization rather than static power spectral density." | Not supported. Phase randomization lowers the depth of a tone by about 0.005. Depth is carried by the spectrum. |

## 5. External evidence

The preregistered QBO comparison asks whether full DRR flags repeated,
published disruptions that rolling volatility, rolling correlation, and a VAR
residual miss, without exceeding a 0.05 holdout false-alarm rate. It does not:
the rate is 0.272, and there are no unique full-DRR detections. The status is
`not_supported`, confined to equatorial stratospheric zonal wind. See
[`docs/external-evidence.md`](docs/external-evidence.md).

## 6. Withdrawn statements

The previous version of this memo reported incremental early-warning lead time
of "+6 to +10 days" ahead of rolling-volatility and VAR models across the
2007–2008, March 2020, and spring 2023 financial stress episodes. It also
reported institution-tier sensitivities and a "+185 bps" regime transition. No
code or data in this repository produced those figures. They are withdrawn.
Any future claim about financial stress episodes needs its own preregistered
protocol, like the QBO study.

## 7. Deliverables

| File | Role |
| --- | --- |
| `src/drr_framework/calibration.py`, `scripts/run_calibration_study.py` | Monte Carlo size, power, memory, and depth study |
| `src/drr_framework/dependent_noise.py`, `scripts/run_dependent_noise_study.py` | Preregistered null-model study under long memory, volatility clustering, and a random walk |
| `src/drr_framework/external_benchmark/`, `scripts/run_structural_change_benchmark.py` | Preregistered external comparison |
| `src/drr_framework/resonance_math_benchmark.py`, `scripts/run_resonance_math_benchmark.py` | Preregistered phase and harmonic benchmark |
| `src/drr_framework/phase_sync.py`, `data_quality.py`, `math_evidence.py` | Experimental phase test, data-quality gate, evidence records |
| `src/drr_framework/sensitivity_tests.py` | Parameter sweeps and placebo checks |
| `src/drr_framework/evidence_card.py`, `scripts/run_drr_validation.py` | Evidence cards whose statistics come from the measured run |
| `assets/web-demo/drr-engine.js`, `index.html` | Live browser lab running the tested port |
| `DRR_BENCHMARKS.md`, `DRR_LIMITATIONS.md` | Tables and known limits |
