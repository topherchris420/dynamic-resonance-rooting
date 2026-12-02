# Competing Hypothesis Engine

A resonance peak or directional DRR edge gives you something to investigate.
This opt-in analysis compares rival predictions for an **aligned, evenly sampled
pair**, without replacing DRR's resonance, rooting, or depth calculations.

## Start with a question

An apparent X → Y edge could reflect direct coupling, an intermediate state,
a driver reaching the channels at different times, or chance. A nonlinear
dependency can also escape a Pearson screen. Which explanation predicts
observations the others cannot? Name the candidate controls and their plausible
offsets before seeing the results. Where feasible, design a sham-controlled
perturbation that separates predictions. Do not read the leaderboard as
probabilities of real mechanisms.

```python
from drr_framework.competing_hypotheses import analyze_hypotheses
from drr_framework.hypothesis_fixtures import make_fixture

trial = make_fixture("common_driver", seed=6200)
report = analyze_hypotheses(
    trial["x"], trial["y"], controls=trial["controls"], control_lags=(2,),
)
first = next(r for r in report["directional"] if r["direction"] == "x_to_y" and r["lag"] == 1)
print(first["p_holm"], first["predictive_models"], first["controls"])
assert report["causal_status"] == "not_identified_from_observations"
```

Open the [interactive explorer](../notebooks/Competing_Hypotheses_Explorer.ipynb)
in Jupyter. Pick a fixture, direction and lag, inspect the ranked models and
their four test blocks, then reveal the generator. The [validation notebook](../notebooks/Competing_Hypotheses_Validation.ipynb)
also demonstrates observational equivalence and the physical perturbation.

The [Two Signals browser study](https://dynamic-resonance-rooting.vercel.app/two-signals.html)
shows the direct and measured-driver fixtures side by side. It runs without
JavaScript and presents precomputed engine results, not a new live estimator.
Regenerate it with `python scripts/build_two_signals.py` after installing the
package, or pass `--check` to verify the checked-in HTML.

## Evidence lanes

| Lane | Measures | Does not establish |
| --- | --- | --- |
| Association | Descriptive Pearson r; prepared phase-locking value and DRR phase-shift diagnostic | Direction or coupling; independent oscillators can agree in phase over a window |
| Directional dependence | Binned TE, non-wrapping truncated time shift (TTS), Holm across both directions and all requested lags | Incremental prediction against a conditional-independence null, a unique causal lag, or physical transfer |
| Measured alternatives | Descriptive conditional TE; held-out log loss for target history alone, plus source, plus named control, or both | That the control is a driver rather than a mediator, proxy, or collider |
| Perturbation | Paired matched contrast and, only when declared independently randomized within pairs, a sign-randomization sharp-null test at a prespecified endpoint | That an effect followed a particular path; transfer outside the tested assignment/intervention |

### Transfer entropy and the surrogate question

The statistic at lag d is I(Y(t); X(t−d) | Y(t−1)), in bits. It is the
difference of two empirical conditional entropies on discretized values, with
one target-history sample. Its finite-sample bias is not removed by reporting the
surrogate median. The engine does not fall back to correlation if phase
or controls are unavailable.

TTS holds the outcome and its history fixed on a central interval. At each
requested d it compares the observed alignment to 2r non-wrapping shifts of
the source; source quantiles are refit separately on each equal-sized slice so
the same statistic is applied to every alignment. With ties counted against the
observed statistic, p = min(1, B / (r + 1)), where B includes the observed
alignment. Dividing by 2r + 1 instead would be anticonservative. Holm correction
covers the 2 × max_lag planned comparisons on this one pair. The validity
statement is for **marginal independence of the processes** under a strictly
stationary shifted source for each test, not independence conditional on Y's
past and not a Granger-causality test. The engine cannot certify stationarity.
Short windows can make any adjusted rejection mathematically impossible
(check `holm_first_rejection_possible`). Choosing radius, lags, pairs, signal
transforms or windows after looking at the results invalidates the confirmatory
interpretation unless accounted for in the design.

### Ranking and control checks

We fit binned categorical predictions on the first two thirds, with bin
cutpoints learned from the training prefix and half-count smoothing. The held-out
suffix is separated by at least the longest history used. A constant training
outcome prevents model ranking; a constant discretized holdout is explicitly
marked. Models for the same
direction and lag share the same test rows and target bins. Rank by lower mean
held-out log loss; report the gain over target history in bits/sample and the
same contrast in four chronological test blocks. Those blocks are a stability
display, **not** independent draws or a confidence interval. Do not select a
winning model on this suffix and then call the same suffix a fresh evaluation;
use a further held-out window for model selection or confirmation.

For each named control at each specified offset, compare the control model to
target history, then add source history. Better prediction with the control and
little additional gain from the source is consistent with a measured alternative;
it is not a conditional significance test or an equivalence claim. Never use
ordinary source shifts for a conditional p-value: doing so can destroy the
source–control dependency that the conditional null must preserve. The engine
compares one control at a time. Discretization, state sparsity, omitted history,
measurement error, feedback, post-treatment adjustment, and unmeasured common
causes can all change rankings. Conditional TE and predictive gain are not the
same estimate and need not agree.

The explorer queues phase separately using the existing 1:1 phase-locking
function and shift diagnostic. Supply aligned radian phases obtained from
scientifically justified, edge-trimmed narrowband signals for real analyses.
The synthetic same-frequency fixture uses a Hilbert illustration. Phase
tests have their own cyclic-shift assumptions and are not included in the
directional Holm family. The raw PLV covers the full aligned sequence; the
existing seam-corrected shift statistic uses one fewer sample. Constant phases
show no oscillation and do not get a phase shift test.

### Physical perturbation

`paired_perturbation(treated, sham, endpoint=...)` accepts matched trial-by-time
arrays in the same units. Returns a descriptive response trace and approximate
paired t interval for the chosen endpoint. The interval assumes independent
pairs and is approximate; it is not an inverted randomization test. Explicitly
declare `randomized_within_pairs=True` only when assignment really was 50/50
and independent across pairs. Exact two-sided sign randomization uses all
assignments through 16 pairs; larger designs use seeded Monte Carlo and a
plus-one correction. Test one prespecified endpoint or adjust any broader
family. Under well-executed randomization, no interference or relevant
carryover, and a credible sham, a contrast can support an assignment effect
in the tested system. Verify isolation, calibration and potential direct
effects of the instrument itself before calling it physical coupling.

## Reproduce the benchmarks

```bash
python -m pip install -e '.[dev]'
OPENBLAS_NUM_THREADS=1 python -m drr_framework.hypothesis_benchmark \
  --trials 32 --seed 6200 --samples 1024 --output /tmp/drr-hypotheses.json
python -m pytest -q tests/test_competing_hypotheses.py
```

The [machine-readable record](../results/expected/competing_hypotheses.json) reports
counts, denominators and Wilson intervals. The scenario names and expected
direction/offset are used to score the results, never supplied to the engine.
Repeated seeds and software versions are recorded; timing depends on the host.
TTS reuses the identical source windows across lags and retains only one
discretized window at a time. At fixed bin count the working memory is linear
in samples plus the lag-by-shift score table; sorting/quantiles are repeated for
distinct shifted windows. No new dependencies or external data are required.

### Results on the recorded seeds

| Scenario | Result |
| --- | --- |
| Independent stationary AR(1) | Any adjusted rejection: **1/32** at 1,024 samples (Wilson 95%: 0.6–15.7%) and **0/32** at 512 samples |
| Strong direct, reverse and nonlinear effects | Prespecified lag/direction rejected and gained held-out prediction in **32/32** runs per case at 1,024 samples |
| Weaker effects at 512 samples | Same dual criterion: **26/32** direct and **23/32** nonlinear |
| Measured mediator or shared driver | With the prespecified measured offset, the control improved prediction and eliminated positive incremental source gain in **32/32** and **29/32** runs, respectively |
| Hidden driver | The forward comparison passed both criteria in **32/32** despite the absence of any direct X → Y path |
| Independently initialized equal-frequency oscillators | Median PLV ≈ **0.985**; no family rejection in **32** runs |
| Independent random walks | Median absolute Pearson r ≈ **0.53**; no family rejection in **32** runs, but the TTS assumption was violated |

No opposite direction met both criteria in the direct, reverse or nonlinear
fixtures. That is a direction-specific diagnostic under dependence, not a
separate type-I error estimate.

The synthetic spring intervention rejected in **32/32** coupled runs and
**5/32** uncoupled runs. The latter exceeds the nominal 5% in this small
sample; the original run is kept. A separate 256-trial repeat with another
fixed seed range rejected **256/256** coupled and **16/256** uncoupled
(6.25%, Wilson 95%: 3.9–9.9%). The repeat reflects sampling variability,
not proof of calibration beyond this design. Reported inference tests the
sharp no-effect null; the noiseless effect and known pathway come from
the simulator. A typical 1,024-sample comparison took about **0.10 s**
on the recorded environment; see individual median and 95th-percentile
measurements in the JSON. Counts, not wall-clock timings, are replay targets.

**Scope.** Synthetic evidence only. The independent-drift fixture violates
stationarity even when it does not reject. Selected fixture strengths are not
representative of a field domain. Neither failure to reject, nor reduced
held-out gain after conditioning, rules out an effect. The two driver fixtures
present the exact same X/Y observations; one additionally exposes the driver.
The validation notebook gives a stronger Gaussian example in which an actual
direct path and a hidden driver yield identical complete observational laws.

A separate [spectrum-matched challenge](planted-phase-challenge.md) keeps
individual power spectra fixed while testing whether the engine finds a
planted relative lag. It reports both false alarms and missed weak signals.

## Reading

Josef Veselý's [*Magie v zrcadle vědy a pseudovědy* (2016)](https://katalog.recek.nkp.cz/titles/87527caa-99df-4f0f-84a1-5acc1642694c)
inspired the question of how to distinguish competing explanations. This module
does not use hermetic claims as evidence or implement a metaphysical mechanism.

- [Schreiber, Measuring Information Transfer (2000)](https://doi.org/10.1103/PhysRevLett.85.461).
- [Yuan and Shou, Truncated Time Shift (2024)](https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.3002758).
- [Holm, Sequentially Rejective Multiple Test Procedure (1979)](https://www.jstor.org/stable/4615733).
- [Runge, Information Transfer and Mediation Along Causal Pathways (2015)](https://doi.org/10.1103/PhysRevE.92.062829).
- [Lachaux et al., Measuring Phase Synchrony (1999)](https://pmc.ncbi.nlm.nih.gov/articles/PMC6873296/).
- [Phipson and Smyth, Monte Carlo Permutation p-values (2010)](https://pubmed.ncbi.nlm.nih.gov/21044043/).
