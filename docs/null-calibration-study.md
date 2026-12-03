# Null calibration of the Quant Lab's dependence-aware tests

**December 2026** · Status: **preregistered** (design frozen before the calibration
and evaluation seeds were run)

## Question

The [correctness audit](quant-lab-correctness-audit.md) replaced an i.i.d. date
shuffle with a circular-rotation null
(`circular_shift_rank_ic_test`). On 200 independent AR(1) pairs
(φ = 0.97, n = 400, 20-day forward volatility) the rotation test rejected 7.5%
of true nulls at a nominal 5%. On a weekly near-unit-root signal against a
60-day target it rejected 6%. Both intervals include 5%, so the audit could
not tell finite-sample noise from systematic miscalibration.

This study asks three things:

1. Is the excess systematic? If so, what causes it?
2. Do non-wrapping surrogates or block methods hold their size better, and
   at what cost in power?
3. Which test should the Quant Lab report, decided by a rule fixed before the
   evaluation results exist?

## Design

Each trial draws a signal path and a daily return path, builds forward
realized volatility (sample std over rows `t + 1 … t + h`) on the daily grid,
samples both at the signal dates, and runs **every method on the same pair**.
The code is in
[`finance/validation/null_calibration.py`](../src/drr_framework/finance/validation/null_calibration.py);
`DEFAULT_CONFIG` holds every number below.

**Null:** the returns are independent of the signal. **Alternative:** daily
log volatility is `a_t + β·x̃_{t−1}`, so the signal leads volatility. Here
`a_t` is the regime component and `x̃` the standardized daily signal.

| Factor | Levels |
| --- | --- |
| Signal persistence (sample grid) | φ ∈ {0, 0.5, 0.9, 0.97, 0.99} |
| Sample size (signal dates) | n ∈ {125, 250, 500, 1000}; 240 weekly; 380 in the D5 replica |
| Horizon and sampling | h ∈ {5, 20, 60} daily; h ∈ {5, 20, 60} weekly (h = 5 weekly has no overlap) |
| Volatility regime | constant; stochastic (AR(1) log-vol, φ = 0.98, sd 0.3); two-state Markov switching (3× vol, stay 0.99/0.97); GARCH(1,1) (0.08, 0.90) |
| Stationary vs integrated | stationary signals decide the recommendation; random-walk signals and random-walk log volatility are reported separately |
| Effect size | β ∈ {0.1, 0.2, 0.4, 0.8} for power |
| Few admissible offsets | h = 60 daily with n ∈ {130, 150, 200}, i.e. K = 11, 31, 81 offsets |
| Diagnostics | circularly stationary AR(1) signals, on which rotation is exactly valid |
| Audit replicas | D5 (zero-start AR(1), 10,000 trials) and D6 (weekly, φ_daily = 0.995, h = 60) |

Trials: 2,000 per null cell (Wilson half-width about ±1 point at 5%),
10,000 for the D5 replica (±0.43), and 400 per power cell. All 107 evaluation
cells use 134,000 trials.

## Methods

| Method | Role | What it assumes |
| --- | --- | --- |
| `rotation_drr` | candidate | The Quant Lab test as implemented: 199 offsets drawn **with replacement** from `[m, n − m]`, `m = overlap + 1` |
| `rotation_exhaustive` | candidate | The same null, every admissible offset once (FFT), no Monte Carlo error |
| `rotation_full_group` | candidate | Every nonzero offset, no band: the exact group test for a circularly stationary signal |
| `rotation_subgroup` | candidate | Offsets that are multiples of `m` only, a subgroup, so exactness survives the band |
| `tts` | candidate | Non-wrapping truncated time shift ([Yuan & Shou 2024](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11398661/), as in the competing-hypotheses engine); proven valid if the shifted series is stationary; `p = B/(r + 1)` |
| `stationary_bootstrap` | candidate | Politis–Romano resampling of the signal alone; Politis–White block length × a tuned multiplier |
| `block_t` | candidate | Ibragimov–Müller t-test across `q` contiguous block ICs |
| `hac_newey_west` | candidate | The existing reference slope test, lag = overlap |
| `iid_pearson`, `shuffle` | reference | Serial independence |
| `tts_naive` | diagnostic | TTS divided by `2r + 1` instead of `r + 1` |
| `rotation_differenced` | remedy | Exhaustive rotation of the first-differenced signal (integrated cells only) |

Every Monte Carlo method uses 199 draws, so p-values are multiples of 0.005 and
`p ≤ 0.05` is the exact 5% rule under exchangeability. (The Quant Lab's
`p < 0.05` with 199 draws has an exact size of 4.5%.)

## Seeds

Trial seeds are `SeedSequence([20261203, phase, crc32(cell id), trial])`;
each method gets its own child stream. Three phases never share a generator:

- **Development (0):** pilots used to size the design and β grid. These
  results are discarded. They suggested the rotation excess is systematic and
  pointed to the band and the seam as mechanisms. H2–H4 were written
  to test that.
- **Calibration (1):** tunes the three methods with a parameter, by the rule
  below, on 8 null and 8 power configurations.
- **Evaluation (2):** every reported number, with the tuned values read from
  the committed calibration artifact and its hash recorded.

## Tuning rule (calibration seeds only)

| Method | Grid |
| --- | --- |
| `tts` | radius = ⌊f·n⌋, f ∈ {0.125, 0.25, 0.375} |
| `stationary_bootstrap` | multiplier ∈ {1, 2, 4, 8} on the Politis–White length, capped at n/2 |
| `block_t` | q ∈ {4, 6, 8, 12} |

A value is admissible if its largest calibration null rate is ≤ α + 0.02.
Among admissible values, the highest mean power at β = 0.4 wins. If none is
admissible, the smallest largest null rate wins.

## Preregistered hypotheses

| ID | Statement | Decision rule |
| --- | --- | --- |
| H1 | The audit's D5 excess is systematic | `rotation_drr`, D5 replica, Wilson lower bound > 5% |
| H2 | The exclusion band alone makes rotation anticonservative | Circular signals, φ ≥ 0.9, pooled paired difference `rotation_exhaustive − rotation_full_group` > 0 (95%) |
| H3 | The wrap seam is a second source | `rotation_full_group`, linear − circular at matched φ ≥ 0.9, n ∈ {125, 500}, Newcombe lower bound > 0 |
| H4 | Drawing offsets with replacement is anticonservative at small K | K = 11: `rotation_drr` lower bound > 5% and paired difference vs exhaustive > 0 |
| H5 | An integrated signal breaks rotation; differencing restores it | `rotation_drr` lower bound > 5% in all four random-walk cells, and no integrated cell's Bonferroni interval for `rotation_differenced` lies above 5% |
| H6 | HAC and i.i.d. Pearson over-reject with overlap and persistence | D6 replica, both lower bounds > 5% |
| H7 | TTS holds its size on every stationary signal | No stationary cell's Bonferroni interval above 5% |
| H8 | TTS has little power when windows overlap | TTS < 25% at β = 0.4 in every power configuration with overlap ≥ 3 |

## Recommendation rule

- **R1:** A candidate **holds its size** if no stationary null cell has a
  Bonferroni-adjusted Wilson 95% interval lying entirely above α. The cells are
  the persistence×size, horizon, weekly, regime, few-offsets and replica panels
  (33 cells), and the family is those 33.
- **R2:** Among those, recommend the highest mean rejection rate over all 60
  power cells.
- **R3:** Within 0.02 of the best counts as a tie. A tie goes to the smaller
  worst-case false-alarm rate.
- **R4:** If no candidate holds its size, recommend the smallest worst-case
  Bonferroni lower bound and say none holds.
- **R5:** Integrated and circular panels are reported, never used to select.

## What this study does not touch

The sealed financial holdout and lead–lag breakdown studies, their source
hashes and their negative verdicts are unchanged. This study is synthetic
throughout and makes no market claim.

## Reproduce

```bash
python -m pip install -e ".[dev]" -c experiments/financial_holdout/requirements.txt
python scripts/run_null_calibration_study.py calibrate --workers 4
python scripts/run_null_calibration_study.py evaluate --workers 4
python scripts/run_null_calibration_study.py report
python -m pytest -q tests/test_null_calibration_study.py
```
