# Null calibration of the Quant Lab's dependence-aware tests

**December 2026** · Status: **preregistered, then run**. The design, hypotheses
and recommendation rule below were committed before the calibration and
evaluation seeds were run. The [Results](#results) section was added afterwards,
and nothing above it changed. The full tables are in
[`results/expected/null_calibration_study.md`](../results/expected/null_calibration_study.md).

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

## Results

All numbers below come from evaluation seeds unless a note says development
seeds. Rates are rejections at `p ≤ 0.05` with Wilson 95% intervals. Notes
marked *exploratory* were not preregistered.

### Verdict

| Question | Answer |
| --- | --- |
| Is the audit's excess systematic? | **Yes.** On 10,000 replicas of the D5 setting, the rotation test as implemented rejected **9.0%** of true nulls (8.5–9.6%). The audit's 7.5% on 200 pairs was a low draw. Under the Quant Lab's own rule (`p < 0.05`, which is `p ≤ 0.045` with 199 draws) the rate is 8.6%. |
| What causes it? | Three separate mechanisms, each confirmed: the exclusion band (H2), the wrap seam (H3) and drawing offsets with replacement when few are admissible (H4). |
| Which test holds its size? | Only the **truncated time shift (TTS)**: worst stationary cell 3.05%, mean 2.1%. Every other candidate has at least one stationary null cell whose Bonferroni-adjusted interval lies above 5%. |
| Preregistered recommendation | **`tts`**, under R2, because it is the only candidate that holds its size. |
| At what cost? | TTS has a mean power of **7.4%** over the 60 power cells. The rotation variants reach 35–51%. TTS is valid, but with overlapping forward windows it can rarely detect anything. |

The rule did its job: it refused to reward power bought with false alarms.
But no test in this study is both valid everywhere and useful under overlap.
The "Recommendation in practice" section below says what that means for the
Quant Lab.

![Methods compared on worst false-alarm rate and mean power](assets/null-calibration/tradeoff.png)

### The rotation excess is systematic, and it shrinks with n

![False-alarm rate by persistence and sample size](assets/null-calibration/size_by_persistence.png)

On the persistence×size panel (h = 20, daily, stochastic volatility), the
Quant Lab's rotation test rejects 5.0–15.7% of true nulls. The excess grows
with signal persistence and falls with sample size:

- At φ = 0.97 it falls from 12.7% at n = 125 to 7.3% at n = 1000.
- At φ = 0 it is 8.3% at n = 125 and gone by n = 500.

The excess is worst in the tail. At the D5 replica, 5.1% of true nulls get
the smallest attainable p-value, 1/200; an exact test would give 0.5%.

![Observed against nominal false-alarm rate](assets/null-calibration/pvalue_calibration.png)

### Three mechanisms

![The band and the seam](assets/null-calibration/mechanisms.png)

**The band (H2, supported).** On circularly stationary signals, rotating over
every nonzero offset is an exact group test, and it held 4.5–5.5%. Removing
the offsets within one forward window of zero, as the Quant Lab does, raised
the rate by **4.0 points**. That figure is a pooled paired difference over six
cells, with 95% CI 3.7–4.4; 493 trials rejected under the band alone and 8
under the full group alone.

The cause is smoothness. When either series is smooth, the cross-correlation
is smooth across offsets. A persistent signal makes it smooth, and so does an
overlapping 20-day target on its own. If the observed alignment is extreme,
its neighbours are extreme too. The full group counts those neighbours
against the observed value, and its exactness rests on treating every offset
alike. The band throws them away, so the observed value is compared only with offsets far from it, and
the far offsets behave like a handful of independent draws rather than K.
This is why rotation over-rejects even at φ = 0 when n is small.

**The seam (H3, supported).** An ordinary stationary series is not circular.
Wrapping it joins its last value to its first. With every nonzero offset
allowed, rotation rejected 6.6% on ordinary AR(1) signals against 4.8% on
circular ones at matched φ ≥ 0.9 and n ∈ {125, 500}. The difference is
**+1.8 points** (Newcombe 95% CI 1.2–2.4).

**Drawing with replacement (H4, supported).**

![Few admissible offsets](assets/null-calibration/few_offsets.png)

With h = 60 and n = 130, only K = 11 offsets clear the band. Exhaustive
rotation can then never reach p ≤ 0.05, since its floor is 1/12. The Quant
Lab draws 199 offsets with replacement from those 11. Whenever the observed
value beats all 11, the result is p = 1/200. This happened in **23.1%** of
true nulls; exhaustive rotation rejected none, a paired difference of
21.2–24.9 points. At K = 31 and K = 81 the drawn and exhaustive rates
converge (14.0% against 11.5%, then 11.4% against 10.8%). The band is then
the dominant cause again.

### Other conditions

![False alarms across horizon, sampling, regime and integrated processes](assets/null-calibration/conditions.png)

- **Horizon.** At φ = 0.97 and n = 500, rotation rejected 6.6% at h = 5,
  7.8% at h = 20 and 10.8% at h = 60. A longer window means a wider band,
  fewer offsets and a smoother target.
- **Weekly sampling** (n = 240): 6.2%, 6.6% and 8.6% at h = 5, 20 and 60.
- **Volatility regime** (φ = 0.97, n = 500, h = 20): constant 7.0%,
  stochastic 7.8%, switching 8.0%, GARCH 8.6%.
- **HAC and i.i.d. p-values (H6, supported).** On the D6 replica, Newey–West
  HAC rejected 38.3% and i.i.d. Pearson 73.7%. Rotation rejected 9.5%. HAC's
  worst stationary cell was 42.3%.

### Integrated processes, reported separately (R5)

| Cell | `rotation_drr` | `rotation_differenced` | `tts` |
| --- | ---: | ---: | ---: |
| Random-walk signal, stationary volatility, n = 250 | 13.7% | 6.65% | 2.0% |
| Random-walk signal, stationary volatility, n = 1000 | 7.6% | 5.6% | 2.3% |
| Random-walk signal and random-walk log volatility, n = 250 | 22.6% | 5.85% | 2.5% |
| Random-walk signal and random-walk log volatility, n = 1000 | 22.0% | 6.25% | 2.1% |
| Stationary signal, random-walk log volatility, n = 250 | 12.6% | 4.85% | 2.4% |
| Stationary signal, random-walk log volatility, n = 1000 | 7.5% | 4.1% | 2.2% |

Rotation breaks badly when both series are integrated: 22% at nominal 5%,
regardless of n. Rotating the first-differenced signal brings every cell back
to 4.1–6.65%. **H5 is nevertheless not supported.** In one cell (random-walk
signal, stationary volatility, n = 250), the Bonferroni interval for the
differenced test, 5.3–8.3%, lies entirely above 5%. Differencing is a large
improvement, not a proven fix.

*Exploratory:* TTS stayed at 2.0–2.5% in every integrated cell. Its validity
proof needs the shifted series to be stationary, and a random walk is not. So
this is an observation about these six cells, not a guarantee.

### Detection power

![Power curves](assets/null-calibration/power_curves.png)

| Method | Worst stationary null | Mean power, 60 cells | Holds size (R1) |
| --- | ---: | ---: | --- |
| `hac_newey_west` | 42.3% | 66.7% | no |
| `rotation_drr` | 23.1% | 50.9% | no |
| `rotation_exhaustive` | 15.4% | 50.7% | no |
| `stationary_bootstrap` | 11.5% | 48.3% | no |
| `rotation_full_group` | 9.6% | 41.4% | no |
| `block_t` | 7.3% | 37.0% | no |
| `rotation_subgroup` | 5.9% | 35.4% | no (one cell, the D6 replica) |
| `tts` | 3.05% | 7.4% | **yes** |

**H8 is not supported as written.** It predicted TTS power below 25% at β = 0.4
in every configuration with an overlap lag of at least 3. That held in 14 of
15 configurations; the exception was daily h = 5 (overlap lag 4), at 54%. TTS
power at β = 0.4 was 0.25–9.5% in every daily h ≥ 20 configuration except
GARCH (16.8%; see Limitations), 20% at weekly h = 20 and 4.75% at weekly
h = 60.

*Exploratory, on development seeds:* the reason TTS loses power is
structural. A forward target `y_t` averages volatility over `t + 1 … t + h`.
A persistent signal that leads volatility therefore correlates more with
`y_t` at the shifts where the signal date falls inside that window than at
shift 0. At φ = 0.97, h = 20 and β = 0.2 (constant volatility), the mean rank
IC was 0.44 at shift 0 and peaked at 0.54 at shift +8. In that mean profile,
19 of the 251 alignments TTS compares, the observed one included, are at
least as large as the observed one. That puts a typical p-value near
19/126 ≈ 0.15, and the count barely moves with β (20 at β = 0.8). This is why TTS power falls as β
rises in several cells, and why only short windows (h = 5) give it power.
Rotation keeps its power because its band excludes exactly those shifts. The
same exclusion is what makes it over-reject under the null.

### Recommendation in practice

The preregistered rule selects **TTS**. These are the conclusions the
evidence supports, and how far each one goes:

1. **A TTS rejection can be trusted.** It held its size in all 33 stationary
   cells and stayed at or below 2.5% in all 6 integrated cells. With overlapping targets it will usually
   not reject, so a TTS non-rejection is weak evidence of no effect.
2. **A rotation p-value is not exact and should not be reported as such.** In
   this design, rotation at nominal 5% rejected 5–16% of stationary true
   nulls, 23% with only 11 admissible offsets and 22% with integrated series.
   The tail is worse still: at the D5 replica it rejected 5.1% at nominal
   0.5%.
3. **No test here is both valid and powerful under overlap.** The full group
   (no band) is exact for circular signals but not for ordinary ones at small
   n and high φ. The subgroup came closest among powered tests (worst 5.9%,
   mean power 35%), but it cannot reject at all when `n/m < 20`, because its
   smallest p-value is `m/n'`. The stationary bootstrap, which resamples only
   the signal, and block t both over-reject.
4. **With integrated series, difference first.** This is an improvement, not
   yet a proven fix (H5).

**Follow-up after the study (not preregistered).** The library's
`circular_shift_rank_ic_test` no longer draws offsets with replacement when
`K ≤ n_rotations`; it uses every admissible offset once, as
`rotation_exhaustive` does, and its p-value floor becomes `1 / (K + 1)`. This
removes the H4 defect (23.1% → 0% at K = 11) and leaves the band and the seam,
so rotation still over-rejects in the other cells. The `rotation_drr` column
above is the version that ran, frozen as `study_rotation_drr` so the committed
artifacts still replay. Calls with `K > n_rotations`, including the audit's D5
and D6 settings, are unchanged draw for draw.

### Limitations

- **The GARCH power alternative is not covariance-stationary at β ≥ 0.4.**
  The effect enters the variance recursion, so its persistence becomes
  `0.08·exp(2β²) + 0.90`: 1.01 at β = 0.4 and 1.19 at β = 0.8. Forward
  volatility then has explosive bursts, and power falls as β rises. On
  development seeds, the median max/median ratio was 16 at β = 0.4 and about
  11,000 at β = 0.8. These two of the 60 power cells are kept as preregistered
  but carry little information. Removing them changes neither R2, because
  only TTS holds its size, nor H8, where TTS power in the GARCH cell is 16.8%.
- `tts_naive`, which divides by `2r + 1`, also held its size here (worst
  5.7%) with mean power 16.5%. It is a diagnostic: the proof does not cover
  it, and it was never a candidate.
- The data are synthetic: AR(1) signals with Gaussian shocks and four
  volatility regimes. Long memory, structural breaks and heavy-tailed real
  signals are outside the design.
- Size-adjusted power is context only and was not used to select.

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
