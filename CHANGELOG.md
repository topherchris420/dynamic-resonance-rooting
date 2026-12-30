# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

---

## [4.3.0] - 2026-12-30

### Upgrading from 4.2.0

No public function or argument was removed, and new arguments are optional. These
results and requirements do change:

- **Lead–lag tests are much stricter.** 4.2.0 shuffled samples and did not correct
  for testing several pairs, so signals with memory often passed by luck. The default
  now shifts whole series and corrects across pairs. The
  [dependent-noise study](results/expected/dependent_noise_null_study.json) measures
  both kinds of null. Recheck any edge that 4.2.0 reported. Pairs that score well
  without passing the test are listed separately, under `candidate_edges`.
- **Resonance depth is version 2.** Do not compare its scores with 4.2.0's.
- **Failures raise.** `analyze_system` no longer returns an empty dictionary when an
  analysis fails. Invalid `embedding_dim`, `tau` or `sampling_rate` values, and NaN or
  infinite samples in `RealTimeDRR`, raise `ValueError`.
- **Jupyter and seaborn are optional.** Install `"drr-framework[notebooks]"` for them.

### Added
- `drr-delay` measures the apparent delay between two channels in paired captures and
  writes an offline report for reviewing a timing regression
  ([guide](docs/delay-review.md)).
- `drr-monitor` runs the offline supervisory monitoring workbench
  ([guide](docs/lfbo-workbench.md)).
- `drr-analyze --timeline-step` follows the strongest pair and its delay through a
  recording. The windows are descriptive and carry no significance test
  ([guide](docs/user-guide.md#track-the-lead-over-time)).
- A private browser lab analyzes a CSV without uploading it.
- Opt-in research modules: competing explanations for two signals
  ([guide](docs/competing-hypotheses.md)), frequency-resolved multivariate geometry
  ([guide](docs/resonance-geometry.md)) and an offline Quant Lab in
  `drr_framework.finance` ([guide](docs/quant-research.md)).
- `RealTimeDRR.update`, `analyze` and `lead_lag`: record every sample cheaply, and
  analyze when a result is wanted. `lead_lag` runs the batch rooting analyzer on
  the live window.
- `event-engine/`, a dependency-free Rust feature engine with per-event plans
  compiled at startup, deterministic replay and an incremental version of the DRR
  lead–lag score. It is a clean-room build of ideas from Jane Street's public
  Flex Model article, and contains none of their code. See
  `event-engine/ARCHITECTURE.md`, `EVIDENCE.md`, `BENCHMARKS.md` and `REPORT.md`.
- Circular-shift surrogates from one FFT table (`drr_framework.circular_surrogates`,
  used by `drr_framework.RootingAnalyzer` for lagged and whitened correlation). A
  rolled pair's lag-l overlap sum equals one entry of the unrolled series'
  circular cross-correlation minus the l wrapped products. Each surrogate then
  costs O(V² max_lag²) instead of O(max_lag n V²). Each surrogate also carries a
  tolerance, and those whose comparisons fall inside it are recomputed with the
  frozen scorer, so p-values and edges are identical. Benchmarks
  (`scripts/benchmark_circular_surrogates.py`,
  `results/expected/circular_surrogates_benchmark.json`) show 11–148× faster analyses
  with peak memory down from 12–153 MiB to 0.5–16 MiB. The DRR-WR-001 artifact
  replays byte for byte. `RootingAnalyzer(fast_circular_surrogates=False)` keeps
  the frozen arithmetic, and `modules.RootingAnalyzer` and every pinned file are
  unchanged. A core-only Lean package (`lean/`) proves the identity over the
  integers in `numpy.roll` coordinates, with axiom guards, NumPy anchors, a
  source scan and a checksum-pinned CI build. See `docs/circular-surrogates.md`.
- Preregistered study DRR-PERP-ALPHA-001 (`experiments/perp_alpha/`,
  `drr_framework.finance.perp_alpha`, `drr_framework.finance.eprocess`,
  `scripts/{fetch,run,issue}_perp_alpha*.py`, `results/expected/perp_alpha/`).
  A power audit found that the 60-month DRR-ALPHA-VAL-001 record needs a net
  information ratio near 1.11 to reach significance, and that its primary
  portfolio has 11% power if true alpha is 2% a year. The redesign trades a daily,
  beta-neutral book of the 30 most liquid Binance USD-M perpetuals on two-day-old
  public archives, net of modeled fees, spread and archived funding. The forward
  record proposed a betting e-process (simulated null crossings of 0.35–0.45%
  within five years). The forward grader now withholds significance because the
  book lacks a guaranteed loss bound. Two conditional alternatives and a paired
  power audit are in [the validity correction](experiments/perp_alpha/forward_validity.md). Validation selected carry + DRR at κ = 0.2.
  On the untouched 2024–2026 holdout it returned −2.3% a year net (Sharpe −0.21);
  three-factor alpha was −4.3% (95% interval −16.4% to +7.8%), and all three gates
  failed. Adding DRR to carry lowered daily net return by 2.0 bps (95% interval
  −3.8 to −0.2). No forward record was started.
- Whitened correlation for directed rooting (`method="whitened_correlation"`,
  `drr-analyze --rooting-method whitened_correlation`, and
  `DRR.rooting(columns, {method: 'whitened_correlation'})` in the browser engine).
  Before scoring, each source and target are filtered by the target's Burg
  autoregressive filter, with the order chosen by AIC (`drr_framework.whitening`).
  The result records the filters under `whitening`. Lagged correlation stays the
  default, so every committed artifact replays unchanged.
- Preregistered paired study DRR-WR-001 (`drr_framework.whitened_rooting`,
  `scripts/run_whitened_rooting_study.py`,
  `results/expected/whitened_rooting_study.{json,md}`, `docs/whitened-rooting.md`).
  With AR(1) 0.95 memory on every channel, whitened correlation recovered a planted
  edge in 200/200 paired trials against 39/200, and reported the reverse edge in
  0/200 against 24/200. On random walks, false alarms fell from 96/400 to 27/400.
  6 of 7 hypotheses were supported. H5, a gain at couplings 0.1–0.2, failed at
  0.1 (b = 17, c = 8, Holm-adjusted p = 0.108).
- The live lab runs both statistics on every window, with a two-row tally, a
  statistic toggle for the edge graph and a **Long memory** preset. Saved windows
  carry the whitened analysis, and `scripts/replay_browser_window.cjs` checks it.
  When the settings match a preset the study measured, the lab's note quotes the
  study's tally. A new landing-page evidence card shows the study, including the
  failed hypothesis.
- Preregistered DRR-Mellin hidden-mode recovery benchmark
  (`drr_framework.mellin_recovery_benchmark`, `scripts/run_mellin_recovery_benchmark.py`,
  `results/expected/mellin_recovery/`, `docs/mellin-recovery-benchmark.md`) and a CI
  workflow that replays every trial. On 12,000 held-out off-grid records, Lomb-Scargle
  (0.694) and NLS (0.688) recovered the hidden log-frequency more often than the
  DRR-Mellin scan (0.666), so the general superiority hypothesis was only partially
  supported (it beat ESPRIT). The scan was the most reliable method tested for
  |beta| = 0.6 envelopes in additive noise on log-uniform grids (+0.146 over
  Lomb-Scargle, +0.086 over NLS). The predicted loss under scale-proportional noise was
  confirmed (366 paired Lomb-Scargle wins to 10). Its 2.5-point cost at beta = 0 missed
  the 3-point non-inferiority margin.
- `drr_framework.mellin.log_mode_profile`: the closed-form candidate surface of
  `fit_log_mode`, tested to select the same candidate.
- Experimental mathematical features, off by default
  (`analyze_system(mathematical_features=...)`, `drr-analyze --mathematical-features`):
  `drr_framework.phase_sync` tests channel pairs for `n:m` phase synchronization
  on the Morlet phase at each dominant frequency, with a Farey ratio search and
  an exact randomization test over every circular shift. A linear phase ramp
  makes the shifted phasor periodic, which removes the seam that inflated shift
  nulls on coherent oscillators. Non-significant pairs with too little phase
  variability are reported inconclusive. `drr_framework.data_quality` adds DFA,
  a quadratic-phase frequency-drift test, linear regularization of gaps and
  irregular timestamps, and abstention. `drr_framework.recurrence` adds
  recurrence quantification and second-order linear recurrences;
  `drr_framework.trajectory_geometry` adds oriented areas with the proof that
  they equal the antisymmetrized lag-one cross-covariance.
  `drr_framework.math_evidence` and `drr_framework.math_features` produce
  deterministic evidence records that separate proven, empirical and hypothetical
  statements and include in-data phase-randomized negative controls.
- Preregistered phase and harmonic benchmark (`drr_framework.resonance_math_benchmark`,
  `scripts/run_resonance_math_benchmark.py`, `results/expected/resonance_math_benchmark.json`).
  On held-out simulations the phase test held 0.003–0.058 on every stationary
  unrelated condition and detected 1:2 and 2:3 coupling in 28.0–35.5% of pairs,
  where DRR rooting detected 2.5–5.0%. It was weaker than rooting for 1:1
  coupling (mean 0.263 against 0.441), so that hypothesis was not supported;
  eight of nine were supported. The study also measured DRR rooting inflated on
  coherent oscillators (0.145), a common jittered clock (0.072) and a shared
  amplitude trend (0.150).
- `docs/mathematical-extensions.md` (definitions and proofs) and
  `docs/resonance-math-report.md` (performance, limitations, Heilmeier review,
  integration recommendations). The framing credits Discovering the Art of
  Mathematics (https://www.artofmathematics.org/books); no content is reproduced.
- Added `drr-analyze`, a local CSV-to-evidence workflow with explicit signal selection,
  sampling checks, finite-value and constant-channel validation, and opt-in differencing.
- Added deterministic JSON and Markdown bundles with named edges, lag units, source
  checksums, run parameters, environment versions, and explicit inference limitations.
- Preserve existing output directories and reject invalid input before exporting results.
- Documented real-data onboarding and added end-to-end and malformed-input regression tests.
- Fixed NumPy trapezoidal-integration compatibility typing under current NumPy stubs.
- Dependent-noise null study (`drr_framework.dependent_noise`,
  `scripts/run_dependent_noise_study.py`): the experiment proposed in
  `docs/MATH_RESEARCH.md`, executed. Exact fractional Gaussian noise
  (Davies–Harte circulant embedding), GARCH(1,1), and random-walk simulators;
  the family-wise error of the circular-shift, phase-randomization, and
  permutation nulls on independent channels of each; power to recover a lag-2
  edge when every channel has long memory; six hypotheses and a decision rule
  fixed before the run, with each outcome recorded beside its rule. The
  committed artifact is `results/expected/dependent_noise_null_study.json`.
  All six hypotheses were supported: the circular-shift and
  phase-randomization nulls hold their 5% family-wise error through Hurst 0.95
  and GARCH(1,1) noise, the permutation null reaches 0.80, and every null is
  inflated on a random walk (0.27–0.89).
  `tests/test_dependent_noise_study.py` reruns a prefix of committed rows
  exactly and recomputes every hypothesis outcome from the rows.
- `surrogate_method="phase_randomization"` for `RootingAnalyzer` and
  `analyze_system`: each series keeps its periodogram exactly, hence its sample
  autocorrelation at every lag, and receives new random phases. It is the null
  of no lead–lag relationship under a stationary linear Gaussian model. The
  placebo module's `fourier_surrogate` now shares the implementation.
- Landing-page evidence card charting the null study, read from the committed
  artifact through `scripts/sync_site_evidence.py` like the other cards.
- Monte Carlo calibration study (`drr_framework.calibration`,
  `scripts/run_calibration_study.py`): family-wise false-alarm rate of the
  rooting test on independent AR(1) series, power to recover a known edge,
  the cost of memory in every channel, and reference distributions of
  resonance depth, all with Wilson intervals. The committed artifact is
  `results/expected/rooting_calibration_study.json`, and tests rerun parts of
  it exactly.
- Live browser lab on the landing page, backed by `assets/web-demo/drr-engine.js`,
  a JavaScript port of `DepthCalculator` and `RootingAnalyzer`.
  `tests/test_web_engine_parity.py` checks it against the Python package under
  Node. The evidence section reads the committed artifacts through
  `scripts/sync_site_evidence.py`.
- Property tests for resonance depth: invariance to the time unit, the FFT grid
  position, gain, and offset.
- `mypy` runs in CI and is clean.
- Preregistered external comparison on the NOAA CPC QBO zonal-wind index:
  fixed public snapshots, published disruption windows, conventional detectors,
  full DRR, spectral and rooting ablations, a temporal holdout, a block-bootstrap
  interval, and a JSON/Markdown artifact. The reviewed run's `claim_status` is
  `not_supported` because full DRR's holdout false-alarm rate exceeds the
  preregistered tolerance. The result is confined to that atmospheric adapter.
- Claim map for the repository: DRR core, validation substrate, and domain
  adapters, with universal operator claims separated from adapter results.
- Optional typed judgment overlay for the LFBO workbench. Local-only mode remains
  the default and makes no judgment network call. Explicitly enabled runs may use
  TypeSafe Jev, a deterministic mock, or a disabled provider after attention
  selection. Judgments are append-only, separate from evidence and analyst
  dispositions, and excluded from the analytical monitoring hash.
- NIST Contingency-based supplementary binary metrology in
  `supervisory.contingency`: explicit label populations, contingency counts,
  MCC, precision/recall, F1/F2, average precision, and threshold sensitivity.
  Pre-specified, earlier-history tuning, and retrospective sensitivity protocols
  remain distinct. Unknown labels, unavailable scores, undefined metrics, and
  dependency failures are surfaced without a local numerical fallback.
- Optional `contingency` extra for Python 3.12 and later, isolating the reviewed
  `contingency-tools==0.2.3` release and its undeclared `beartype` requirement.
  DRR retains Python 3.8 base support; older runtimes surface backend
  unavailability. Existing event detection and Phase 1 scoring are unchanged.
- Conventional challenge models in `supervisory.challenge_models`: fixed-lag VAR
  forecast errors and pooled panel logit probabilities, refitted at each review
  from ingestion-constrained vintages. Frozen specifications and results retain
  exact windows, source records, label availability, fitted parameters, training
  normalization, numerical diagnostics, and explicit withholding reasons.
- Separate `supervisory.challenge_evaluation` outcome analysis: known-event
  detection, actual alert/event timing, alert burden, missing outcomes, unscored
  events, censoring, and disagreement with a matched DRR run. Sparse inventories
  withhold performance comparisons; unknown outcomes never become non-events.
- Optional `econometrics` extra using statsmodels; the CI Python matrix installs
  this extra to exercise the conventional models. Existing scalar baselines,
  event-backtest fields, state-space estimators, and evidence-ledger semantics
  retain their contracts. These additions provide research implementation
  evidence and remain subject to independent conceptual-soundness review.
- **State-space smoothers** (`drr_framework.smoothers`), a dependency-free NumPy
  port of the smoothing routines in the New York Fed's
  [`StateSpaceRoutines.jl`](https://github.com/FRBNY-DSGE/StateSpaceRoutines.jl):
  the Hamilton/Rauch–Tung–Striebel fixed-interval smoother
  (`hamilton_smoother`), Koopman disturbance smoother (`koopman_smoother`), and
  the Durbin–Koopman (`durbin_koopman_smoother`) and Carter–Kohn
  (`carter_kohn_smoother`) simulation smoothers. Smoothing recovers cleaner
  latent resonance trajectories and, for the first time in DRR, an estimate of
  the structural shocks that drove the system, plus posterior credible bands
- **Tempered particle filter** (`drr_framework.particle_filter`) after
  Herbst & Schorfheide (2019), for likelihood evaluation of *nonlinear*
  resonance systems (`tempered_particle_filter`, `NonlinearStateSpaceModel`).
  Adaptive tempering keeps particle inefficiency near a target, with
  systematic/multinomial resampling and a self-adapting random-walk
  Metropolis–Hastings mutation step
- **Chandrasekhar recursions** (`chandrasekhar_recursion`) and stationary
  initialization (`stationary_initialization`) for fast, exact likelihood
  evaluation of stable time-invariant systems
- `analyze_resonance_state_space` now runs a Kalman smoother by default
  (`smooth=True`, `smoother_method="koopman"`) and attaches the smoothed
  states, shocks, and uncertainty-reduction diagnostics to every DRR analysis;
  `examples/state_space_lab.py` demonstrates the full filter → smooth →
  simulate → particle-filter workflow
- Morlet wavelet resonance detection (`method="wavelet"`): an FFT-based
  continuous wavelet transform with peak selection on the global wavelet
  spectrum, parabolic peak refinement, and a returned `scalogram` and
  `time_axis` that localize resonances in time for nonstationary signals
- `analyze_system` accepts `method` and `peak_height_ratio`, so Welch or
  wavelet detection can be used end to end instead of always falling back to
  FFT
- `RealTimeDRR` accepts `analysis_interval` to run the full analysis every
  N-th point on high-frequency streams (default 1 keeps existing behavior)
- `plot_results` accepts `show=False` for headless or batch environments
  (the figure is closed after optional saving instead of displayed)

### Changed
- The home page opens with an experiment: two traces, one question, and DRR's
  answer beside the planted truth. A scoreboard shows all seven tests on outside
  data, one supported and six not. The calibration charts moved to `evidence.html`.
- The CSV lab reads the signals and sampling rate from the file, accepts a dropped
  file, runs its significance test by default and starts with a plain-English
  answer. It names a leader only when the delayed match clearly beats both no delay
  and the reverse order. Scores, p-values and exports are unchanged.
- `drr-analyze recording.csv` works without other options. It prints the columns,
  rate and window it chose. Fully specified commands keep their run IDs.
- Every page shares one look, a phone menu, link previews and self-hosted fonts. No
  page requests anything from another host.
- **Install:** `jupyter`, `notebook` and `seaborn` moved from the core dependencies
  to a `notebooks` extra. Use `pip install "drr-framework[notebooks]"` for them.
- `drr_framework.RootingAnalyzer` is now defined in `drr_framework.rooting`. It extends
  the frozen `drr_framework.modules.RootingAnalyzer` with `"whitened_correlation"` and
  rejects an unknown `method` with a `ValueError`, where the frozen class silently scored
  lagged correlation. `modules.py` is unchanged, because sealed studies record its SHA-256.
- `drr-analyze` prints a findings summary (dominant frequencies, resonance depth,
  significant lead-lag edges) and reports data errors without the usage block, with a
  fix: available columns, a likely non-comma delimiter, the first irregular timestamp
  and implied rate, or a window size that fits. Every option documents its default.
- The browser lab adds one-click experiments (weak link, no link, pure rhythm, noisy
  sensor), Reset, shareable settings in the URL with **Copy link**, and a plain-language
  "How to read these results" panel.
- New 55-second film, *Where It Starts*, playing inline at the top of the README as a silent looping preview
  that links to the full video with sound: one continuous
  hand-drawn camera move from a notebook page into a pond and its roots and back. It is
  rendered frame by frame from `assets/film/ad/index.html` with a synthesized piano score
  (`scripts/render_ad.cjs`, `scripts/make_ad_audio.py`); every figure comes from the README.
- The README leads with a four-step quick start (browser, known example, your own CSV,
  Python API), CSV requirements and how to read the output; study detail follows.
- `DynamicResonanceRooting.time_delay_embedding` calls the shared
  `recurrence.delay_embedding`; results and error messages are unchanged.
- `tests/test_depth_invariants.py` compares committed edges one at a time,
  because pytest 9.2 rejects `pytest.approx` on a list of dicts.
- Resonance depth is now `drr_composite_v2`. The target frequency is refined to
  sub-bin precision, and the temporal-persistence tolerance is one bin of the
  segment spectrum instead of `max(bin, 0.5)` in the caller's units. Scores for
  a fixed input differ from v1; the preregistered QBO artifact is unchanged.
- Surrogate scoring for lagged-correlation rooting is batched. P-values are
  identical to the one-at-a-time path for the same seed.
- `DRR_BENCHMARKS.md` and `DRR_VALIDATION_REPORT.md` report only measured
  results. The financial stress-episode tables and the "+6 to +10 days"
  lead-time statement had no generating code or data and are withdrawn.
- The validation runner's evidence card takes its p-value from the measured
  rooting result instead of a hard-coded 0.01, and describes one experiment.
- The reproduction summary adds `expected_edge_adjusted_p_value` and
  `minimum_attainable_p_value`.
- Typed-judgment policy `v2` emits `EVIDENCE_REVIEWABLE` where policy `v1`
  emitted `READY`. The decision rule is unchanged. `EVIDENCE_REVIEWABLE` means
  the packet is coherent enough for ordinary human review. Stored `v1` records
  remain readable. New workbench runs accept policy `v2` only.
- Vectorized lagged-correlation rooting scores (one cross-correlation matrix per
  lag instead of a `corrcoef` call per variable pair), speeding up
  `RootingAnalyzer.analyze` and its surrogate testing by ~6x on typical panels
- Rooting now separates exploratory `candidate_edges` from statistically
  significant edges, exposes `score_matrix` as the canonical rooting matrix
  with `transfer_entropy` as a compatibility alias, and defaults to
  circular-shift surrogates with max-statistic correction so the graph only
  shows edges that survive the stated test
- Recalibrated the QBist agent likelihood: the logistic is now centered at a
  resonance depth of 0.5 (depth 0 → 0.1, depth 1 → 0.9), so shallow resonances
  lower the belief instead of leaving it stuck at or above the prior
- `analyze_system` now raises on failure (with a logged traceback) instead of
  silently returning an empty dict
- `calculate_resonance_depths` resets the QBist agent to its prior on each
  call, so repeated analyses on one instance produce identical belief states
- `DynamicResonanceRooting` validates `embedding_dim`, `tau`, and
  `sampling_rate` at construction
- The Heston benchmark now always uses `numpy.random.default_rng` with
  pre-drawn correlated shocks instead of the legacy global NumPy RNG when no
  seed is given (seeded draws are still deterministic, but differ from
  previous versions)

### Fixed
- `drr_framework.RootingAnalyzer` scored two channels that do not move as
  perfectly linked (1.0 in both directions) at ordinary non-zero levels. In a
  surrogate test that also hid every real edge. Flat channels now score 0. All
  other scores keep their exact bits. `modules.RootingAnalyzer` is pinned by
  sealed studies and keeps the old behavior. The browser engine has the same fix.
- `ResonanceNavigationEngine` could pick a stuck sensor as its control root. It
  used the pinned scorer, which gave two stuck channels a perfect link, and it
  read a phase from the rounding noise of a constant channel. The level at which a
  sensor is stuck no longer affects the control output. Moving channels are
  observed exactly as before.
- `RealTimeDRR` reported frequencies at fixed sampling rates (100 Hz for
  resonances, 1 Hz for depth). It now takes `sampling_rate` and uses it for both.
  The default of 100 Hz leaves `dominant_freq` as it was; `target_frequency_hz` is
  now also in Hz at that rate.
- `RealTimeDRR` turned a NaN or infinite sample into a full window of depth 0 and
  "no anomaly". It now raises `ValueError` and leaves the window alone.
- `circular_shift_rank_ic_test` (and the Quant Lab's `fwd_vol_rotation_pvalue` and
  `run_negative_controls`, which call it) now enumerates every admissible offset when
  there are no more of them than `n_rotations`, instead of drawing with replacement.
  With K = 11 admissible offsets the old draw reported p = 1/200 whenever the observed
  alignment beat all 11, a 23.1% false-alarm rate at nominal 5% (null-calibration study,
  H4). Calls with more offsets than rotations are unchanged. The study keeps the version
  it measured as `null_calibration.study_rotation_drr`, so its artifacts still replay.
- Circular-shift surrogates were drawn from a multinomial split that placed
  every surrogate near evenly spaced offsets. The null was far too narrow, and
  the max-statistic test rejected 14% of true nulls on white noise and 19–30%
  on red noise at a nominal 5%. Offsets are now uniform over every valid
  configuration, and the measured family-wise error is 0.040–0.062.
- Temporal persistence treated any series sampled at low rates (monthly, 1 Hz)
  as persistent, so depth depended on the time unit.
- A clean tone's phase coherence ranged from 0.76 to 0.996 depending on where
  it fell on the FFT grid.
- The placebo suite's phase shuffle was not a valid real-valued surrogate, and
  `depth_reduction_from_shuffle` reported the surrogate's depth, not a
  reduction.
- Committed reproduction and quickstart summaries were stale; they are
  regenerated and guarded by fresh-run tests.
- The landing page displayed readings computed from the mouse position.
- GitHub Actions `checkout`, `setup-python`, `upload-artifact`, and the PyPI
  publish action are pinned to releases that declare the Node 24 runtime.
  `ACTIONS_ALLOW_USE_UNSECURE_NODE_VERSION` is removed.
- Conventional challenge snapshots now restrict semantic validation to the
  requested dates while preserving vintage and lineage rules. Panel logit
  distinguishes required lag inputs from unused rectangular padding, so only
  missing predictors referenced by its fixed design withhold estimation.
- `MarkovChain` stationary distribution had the wrong length when eigenvalue 1
  had multiplicity greater than one (e.g. reducible chains); a single
  eigenvector is now selected
- `QBistAgent.reset()` now restores the prior belief instead of only clearing
  the history
- `RealTimeDRR.reset()` also resets the anomaly detector history
- `drr_framework.__version__` reported a stale `0.2.0`; it is now
  single-sourced from the installed package metadata
- Links and images in the project description on PyPI point at the release's tag. As
  relative paths they did not resolve there.
- The publishing workflow stops when the release tag and package version disagree, and
  tries the built wheel before uploading. `v4.2.1` had been tagged on 4.2.0.

---

## [4.2.0] - 2026-07-09

### Added
- **Macro Stability & Banking Skin Cockpit**: FFIEC 002 / FR Y-9C SQL extraction with Tableau dashboard integration
- **DSGE-style State-Space Diagnostics**: Python-native state-space representation, Kalman filtering, likelihood diagnostics
- **Audience-Aware Workflows**: Physics lab, policy lab, and supervisory review workflows with audience-specific JSON/Markdown reporting
- **Fed-Aligned Supervisory Presets**: SR 11-7 style readiness packets and model-risk cards for regulatory compliance
- **Deterministic Validation Harness**: For research reproducibility
- **Package and Citation Files**: setup.py, CITATION.cff
- **NumPy Fallback**: Compatibility layer for scipy-free runtime environments
- **Research-Grade Outputs**: JSON/Markdown export for reviewer navigation

### Changed
- Package layout optimized for reviewer navigation
- Black configuration updated for extend-exclude string regex
- Ruff linter exclusions for Tableau files
- Formatter CI focused on maintained sources

### Fixed
- PyPI badge links corrected
- Black extend-exclude configuration corrected

---

## [2.0] - 2026-03-15

### Added
- Core resonance detection via FFT and Welch PSD
- Causal rooting analysis with transfer entropy and lagged correlation
- Resonance depth composite scoring
- State-space diagnostics
- Phase-transition detection
- Benchmark generators (Lorenz, Rössler, Heston, FitzHugh-Nagumo)
- Multi-format exports (JSON, CSV, Markdown, Plots)

### Changed
- Initial release structure

---

## [1.0.0] - 2025-08-03

### Added
- Initial proof-of-concept release

---

[Unreleased]: https://github.com/topherchris420/dynamic-resonance-rooting/compare/v4.3.0...HEAD
[4.3.0]: https://github.com/topherchris420/dynamic-resonance-rooting/releases/tag/v4.3.0
[4.2.0]: https://github.com/topherchris420/dynamic-resonance-rooting/releases/tag/v4.2.0
[2.0]: https://github.com/topherchris420/dynamic-resonance-rooting/releases/tag/v2.0
[1.0.0]: https://github.com/topherchris420/dynamic-resonance-rooting/releases/tag/v1.0.0
