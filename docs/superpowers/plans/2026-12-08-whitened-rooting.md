# Whitened Rooting Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add target-whitened lagged correlation (`whitened_correlation`) as an opt-in rooting statistic across Python, CLI, browser engine and live lab, and publish the paired study DRR-WR-001 that measures it against the current statistic.

**Architecture:** A new `whitening` module fits one Burg autoregressive filter per column (order by AIC) and builds one whitened block per target. `RootingAnalyzer` scores each target's column on its own block and reuses the existing surrogate, correction and edge code, with each surrogate's per-variable transform shared across blocks. A study module runs both statistics on identical data with identical surrogate seeds and records hypotheses next to outcomes.

**Tech Stack:** Python 3.8+ with NumPy and SciPy (already dependencies), vanilla JavaScript (UMD engine, no build step), pytest, Node for parity tests, Playwright for browser tests.

**Spec:** `docs/superpowers/specs/2026-12-08-whitened-rooting-design.md`

## Global Constraints

- Defaults stay `lagged_correlation` everywhere; existing outputs and committed artifacts must replay unchanged.
- No new runtime dependency. Python syntax must stay 3.8-compatible (`typing.Optional`, no `|` unions, no `match`).
- Black and Ruff at line length 100; mypy over `src/drr_framework` must pass.
- Default order cap: `max(1, min(floor(10*log10(n)), (n - 1) // 4))`; AIC `n*ln(sigma2_p) + 2p`, lowest order on ties; constant column gets order 0.
- Blocks use linear filtering from row `P = max(orders)`; never wrap a filter around the series ends.
- Study root seed `20261208`; 512 samples; 99 circular-shift surrogates; alpha 0.05; max-statistic correction.
- Do not edit `assets/web-demo/csv-lab.*` or `csv-worker.js` (open PR #116).
- Copy is plain and concrete, counts carry denominators, and a failed hypothesis is reported as failed.

## Review Focus

- Short records whose selected orders consume most rows (a 40-row CSV) must raise a clear `ValueError` naming the remedy, not an index error. Pinned in Tasks 2 and 3.
- A constant column must give order 0 and zero scores with no NaN. Pinned in Tasks 1 and 2.
- A noiseless sinusoid drives Burg reflection coefficients toward ±1; filters and scores must stay finite. Pinned in Task 1.
- Price-scale data (offset 1e9) must give the same scores as the centered data within 1e-9. Pinned in Task 2.
- A near-white series can make AIC near-tied, so JS and Python must still pick the same order on the parity fixtures. Pinned in Task 4.

---

### Task 1: Whitening primitives

**Files:**
- Create: `src/drr_framework/whitening.py`
- Test: `tests/test_whitening.py`

**Interfaces:**
- Produces: `default_whitening_order(n_samples: int) -> int`; `burg_ar(series: np.ndarray, max_order: int) -> Tuple[List[np.ndarray], np.ndarray]` (filters `a` with `a[0] == 1` for orders 0..max_order, and innovation variances); `select_whitening_filter(series: np.ndarray, max_order: int) -> np.ndarray`; frozen dataclass `WhitenedTargets(blocks: np.ndarray, orders: Tuple[int, ...], coefficients: Tuple[Tuple[float, ...], ...], max_order: int, rows_used: int)` with `metadata() -> Dict[str, Any]` returning `{"filter": "target_autoregressive", "estimator": "burg", "order_selection": "aic", "max_order", "orders", "coefficients", "rows_used"}` as plain lists; `whiten_targets(data: np.ndarray, max_order: Optional[int] = None) -> WhitenedTargets` where `blocks.shape == (K, n - P, K)` and `blocks[j][:, i] = sum_l a_j[l] * x_i[t - l]` for `t` in `P..n-1` on demeaned columns.

- [ ] **Step 1: Write failing tests**

```python
def test_default_order_cap():
    assert default_whitening_order(512) == 27
    assert default_whitening_order(32) == 7
    assert default_whitening_order(5) == 1

def test_burg_recovers_a_long_ar2():
    # x_t = 1.5 x_{t-1} - 0.75 x_{t-2} + e_t, n = 20000, seed 0
    a = select_whitening_filter(x, default_whitening_order(len(x)))
    assert len(a) - 1 >= 2
    np.testing.assert_allclose(a[:3], [1.0, -1.5, 0.75], atol=0.03)

def test_aic_prefers_low_order_on_white_noise():   # n = 4096, seed 1
    assert len(select_whitening_filter(w, 36)) - 1 <= 2

def test_constant_and_noiseless_series_stay_finite():
    assert list(select_whitening_filter(np.full(64, 3.0), 10)) == [1.0]
    a = select_whitening_filter(np.sin(0.3 * np.arange(256)), 20)
    assert np.all(np.isfinite(a))

def test_blocks_align_with_a_direct_linear_filter():
    # 3 columns (AR(0.9), white, sinusoid+noise), n = 300
    w = whiten_targets(data)
    P = max(w.orders)
    assert w.blocks.shape == (3, 300 - P, 3) and w.rows_used == 300 - P
    # recompute blocks[j][:, i] with np.convolve on demeaned columns and compare to 1e-12
    assert json.loads(json.dumps(w.metadata()))["orders"] == list(w.orders)
```

- [ ] **Step 2: Run** `python -m pytest tests/test_whitening.py -q` — expect ImportError.
- [ ] **Step 3: Implement** `whitening.py`. Burg recursion on the demeaned series: forward errors `f = x[1:]`, backward `b = x[:-1]`; each stage `k = -2 f·b / (f·f + b·b)` (0 when the denominator is 0), `a = [a, 0] + k [a, 0][::-1]`, `sigma2 *= 1 - k*k`, then `f, b = (f + k b)[1:], (b + k f)[:-1]`. Order-0 variance is `x·x / n`. AIC uses `max(sigma2, np.finfo(float).tiny)`.
- [ ] **Step 4: Run** the tests — expect PASS.
- [ ] **Step 5: Commit** `git add src/drr_framework/whitening.py tests/test_whitening.py && git commit -m "Add Burg autoregressive whitening for rooting"`

### Task 2: `whitened_correlation` in `RootingAnalyzer`

**Files:**
- Modify: `src/drr_framework/modules.py` (`RootingAnalyzer.analyze` and new private helpers), `src/drr_framework/analysis.py` (docstrings name the new value)
- Amended at final review: the code lives in `src/drr_framework/rooting.py`, a subclass of the frozen `modules.RootingAnalyzer`. `modules.py` stays byte-identical because sealed studies hash it.
- Test: `tests/test_whitened_rooting.py`

**Interfaces:**
- Consumes: `whiten_targets` from Task 1.
- Produces: `RootingAnalyzer.analyze(data, max_lag=1, n_surrogates=0, random_state=None, alpha=0.05, method="lagged_correlation", surrogate_method="circular_shift", correction="max_statistic", whitening_max_order=None) -> dict`. With `method="whitened_correlation"` the dict has `method == "whitened_correlation"`, every existing key, and `whitening` (Task 1 metadata). Module constant `ROOTING_METHODS = ("lagged_correlation", "transfer_entropy", "whitened_correlation")`.

- [ ] **Step 1: Write failing tests**

```python
def test_whitened_finds_the_memory_edge_without_a_reverse_edge():
    # simulate_directed_pair(512, 0.3, 2, 0.9, default_rng(SEED)); pick SEED where lagged correlation misses
    lagged = RootingAnalyzer().analyze(data, max_lag=4, n_surrogates=99, random_state=3)
    whitened = RootingAnalyzer().analyze(data, max_lag=4, n_surrogates=99, random_state=3,
                                         method="whitened_correlation")
    assert not any(e["source"] == "dim_0" and e["target"] == "dim_1" and e["lag"] == 2
                   for e in lagged["significant_edges"])
    assert [(e["source"], e["target"], e["lag"]) for e in whitened["significant_edges"]] == [("dim_0", "dim_1", 2)]

def test_whitened_contract_and_determinism():  # keys, whitening rows_used, adjusted >= raw, same seed -> same dict
def test_every_surrogate_method_runs_on_whitened_blocks():  # circular_shift, phase_randomization, permutation
def test_short_record_raises_a_clear_error():
    with pytest.raises(ValueError, match="Whitening leaves"):
        RootingAnalyzer().analyze(np.random.default_rng(0).standard_normal((40, 3)).cumsum(0), max_lag=12,
                                  n_surrogates=9, method="whitened_correlation")
def test_constant_column_scores_zero():  # column 2 constant -> scores[:, 2] == 0 and scores[2, :] == 0, no NaN
def test_scores_ignore_offset_and_scale():  # data * 7 + 1e9 per column -> score_matrix equal within 1e-9
def test_facade_forwards_whitened_method():
    result = DynamicResonanceRooting(sampling_rate=200).analyze_system(
        data, multivariate=True, window_size=256, state_space=False, rooting_max_lag=4,
        rooting_n_surrogates=19, rooting_random_state=1, rooting_method="whitened_correlation")
    assert result["rooting_analysis"]["method"] == "whitened_correlation"
```

- [ ] **Step 2: Run** `python -m pytest tests/test_whitened_rooting.py -q` — expect failures.
- [ ] **Step 3: Implement.** In `analyze`, branch on `method == "whitened_correlation"` before `_score_matrix`: build `WhitenedTargets`, require `rows_used >= max(n_variables * (max_lag + 1), max_lag + 2)` for circular shifts (else `ValueError("Whitening leaves {m} rows; ... use fewer lags or a lower whitening_max_order")`), compute scores and lags per target with `_lagged_correlation_scores(blocks[j], max_lag)` column `j`. Add `_whitened_surrogate_statistics(blocks, observed, max_lag, n_surrogates, random_state, surrogate_method)`: batch surrogates like the lagged path; each surrogate draws offsets with `_circular_shift_offsets(m, K, max_lag + 1, rng)` (or one `rng.permutation(m)` per variable, or one `rng.uniform(0, 2π, (m // 2 + 1, K))` phase rotation per surrogate that leaves bins 0 and Nyquist unrotated), applies it to every block, reshapes to `(B*K, m, K)` for `_stacked_lagged_correlation_scores`, and takes `full[:, ar, :, ar].transpose(1, 2, 0)` as the `(B, source, target)` matrices. P-value formulas are the existing ones.
- [ ] **Step 4: Run** the new tests plus `tests/test_drr_framework.py tests/test_calibration_study.py tests/test_dependent_noise_study.py -q` — expect PASS (existing replays prove the default path unchanged).
- [ ] **Step 5: Commit** `git commit -m "Add target-whitened lagged correlation to rooting"`

### Task 3: `drr-analyze --rooting-method`

**Files:**
- Modify: `src/drr_framework/csv_analysis.py`
- Test: `tests/test_csv_analysis.py`

**Interfaces:**
- Consumes: Task 2's `method` and `whitening`.
- Produces: `analyze_csv(..., rooting_method: str = "lagged_correlation")`; `parameters["rooting_method"]`; `payload["rooting"]["whitening"]` with column names under `"columns"`; CLI flag `--rooting-method {lagged_correlation,whitened_correlation}`.

- [ ] **Step 1: Write failing tests** — `test_whitened_statistic_is_recorded_reported_and_finds_the_sample_edge` (sample CSV, `rooting_method="whitened_correlation"`, `n_surrogates=99`: edge dim_0→dim_1 lag 2 significant, `parameters["rooting_method"] == "whitened_correlation"`, report contains "whitened lagged correlation" and each column's whitening order, JSON has no NaN); `test_cli_accepts_the_whitened_flag(tmp_path)` via `main([...,"--rooting-method","whitened_correlation"])` returning 0 and summary line `Lead-lag statistic: whitened lagged correlation`; `test_whitened_short_csv_reports_remedy` (40-row CSV, `--max-lag 12` exits 2 with "Whitening leaves").
- [ ] **Step 2: Run** — expect failures.
- [ ] **Step 3: Implement**: validate the value, pass `method=`, add a report line "Statistic: whitened lagged correlation; target AR orders: name p, ..." and the terminal line above when whitened; keep the default report text unchanged.
- [ ] **Step 4: Run** `python -m pytest tests/test_csv_analysis.py -q` — PASS.
- [ ] **Step 5: Commit** `git commit -m "Expose whitened rooting in drr-analyze"`

### Task 4: Browser engine and parity

**Files:**
- Modify: `assets/web-demo/drr-engine.js`
- Test: `tests/test_web_engine_parity.py`

**Interfaces:**
- Produces: `DRR.defaultWhiteningOrder(n)`, `DRR.selectWhiteningFilter(series, maxOrder) -> Float64Array`, `DRR.whiten(columns, maxOrder) -> {blocks, orders, coefficients, maxOrder, rowsUsed}` (`blocks[j][i]` is a `Float64Array` of length `rowsUsed`), and `DRR.rooting(columns, {method: 'whitened_correlation', whiteningMaxOrder})` returning the existing fields plus `method: 'whitened_correlation'` and `whitening: {orders, coefficients, max_order, rows_used}`. The default call stays byte-identical.

- [ ] **Step 1: Write failing tests** — `test_whitening_orders_and_coefficients_match_python` (fixtures: AR(0.9) n=512, white n=512, noiseless sine n=256, sine+noise n=301, constant n=64: orders equal, coefficients within 1e-9); `test_whitened_rooting_scores_lags_and_candidates_match_python` (3-column memory pair, `nSurrogates: 0`: scores/lags/candidates equal within 1e-9); `test_javascript_whitened_test_holds_size_and_finds_memory_edge` (60 independent AR(0.9) triples at 99 surrogates: at most 8 with any edge; 20 memory pairs: at least 18 exact recoveries).
- [ ] **Step 2: Run** `python -m pytest tests/test_web_engine_parity.py -q` — expect failures.
- [ ] **Step 3: Implement** a line-for-line port of Task 1 and Task 2's whitened path, reusing `laggedCorrelationScores`, `circularShiftOffsets`, `roll` and `createRng`.
- [ ] **Step 4: Run** the parity tests and `node --check assets/web-demo/drr-engine.js` — PASS.
- [ ] **Step 5: Commit** `git commit -m "Port whitened rooting to the browser engine"`

### Task 5: Study DRR-WR-001

**Files:**
- Create: `src/drr_framework/whitened_rooting.py`, `scripts/run_whitened_rooting_study.py`, `tests/test_whitened_rooting_study.py`, `results/expected/whitened_rooting_study.json`, `results/expected/whitened_rooting_study.md`

**Interfaces:**
- Consumes: `RootingAnalyzer`, `simulate_ar1`, `simulate_directed_pair`, `binomial_rate` (calibration), `simulate_fractional_gaussian_noise`, `simulate_garch`, `simulate_random_walk`, `is_controlled` (dependent_noise).
- Produces: `SCHEMA_VERSION = "drr-whitened-rooting-study-v1"`, `METHODS`, `DEFAULT_CONFIG` (sections and seven hypotheses exactly as the spec's tables), `simulate_lab_window(rng, *, coupling, lag, rhythm, noise, n_samples=512, burn_in=64) -> np.ndarray` (port of `System.step` in `assets/web-demo/script.js`), `mcnemar_exact(b: int, c: int) -> float`, `holm(p_values: Sequence[float]) -> List[float]`, `run_whitened_rooting_study(config=None, workers=1) -> Dict[str, Any]`, `evaluate_hypotheses(artifact: Mapping) -> List[Dict]`, `render_whitened_rooting_report(artifact) -> str`.

- [ ] **Step 1: Write failing tests** — `test_mcnemar_and_holm` (`mcnemar_exact(0, 10) == 2 * 0.5**10`, `mcnemar_exact(3, 3) == 1.0`, `holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]`); `test_lab_generator_matches_the_browser_design` (zero coupling makes dim_1 independent of dim_0's past; coupling 0.5 gives lag-2 correlation near 0.5 on average); `test_small_study_is_deterministic_and_renders` (trials scaled to 4, workers 1 vs 2 identical, report mentions every hypothesis id); `test_committed_hypotheses_follow_from_committed_rows`; `test_committed_rows_replay_on_a_prefix` (first 3 trials of one row per section reproduce the committed event indices).
- [ ] **Step 2: Run** — expect ImportError.
- [ ] **Step 3: Implement.** Each row seeds `np.random.default_rng(SeedSequence([root, section_index, row_index]))` for data and uses surrogate seed `root + 1000 * section_index + 100000 * row_index + trial` for both methods. Rows store per-method `binomial_rate`s and event trial indices; paired rows store discordant counts `b` (only whitened) and `c` (only lagged) and the exact p-value. Hypothesis rules read only rows. The report states that a pilot on development seeds chose the statistic and hypotheses. The script mirrors `run_dependent_noise_study.py` (`--output-dir`, `--trials-scale`, `--workers`).
- [ ] **Step 4: Run** the tests with the committed artifact absent-safe, then generate it: `python scripts/run_whitened_rooting_study.py --workers 4` and rerun the tests — PASS. Record runtime in the commit message.
- [ ] **Step 5: Commit** `git commit -m "Run the paired whitened rooting study DRR-WR-001"`

### Task 6: Live lab comparison

**Files:**
- Modify: `index.html` (lab section), `assets/web-demo/script.js`, `assets/web-demo/style.css`, `scripts/replay_browser_window.cjs`
- Test: `tests/test_web_window_replay.py`, create `tests/test_web_lab_browser.py`

**Interfaces:**
- Consumes: Task 4's `DRR.rooting(..., {method: 'whitened_correlation'})`.
- Produces: element ids `#verdict-found-whitened`, `#tally-whitened-hit`, `#tally-whitened-miss`, `#tally-whitened-false`, statistic toggle buttons `[data-statistic="lagged"|"whitened"]`, preset `data-preset="memory"` (`rhythm: 0`), URL parameter `statistic`, and saved-window field `analysis.whitened = {rooting_options, candidate_edges, significant_edges, whitening}` that the replay verifies when present.

- [ ] **Step 1: Write failing tests** — replay test: a record with `analysis.whitened` reproduces, and editing a whitened edge's p-value yields `differences == ['whitened']`; browser test `test_lab_compares_both_statistics_and_exports_them` (load `/index.html?rhythm=0&statistic=whitened#lab`, wait for `#tally-runs` ≥ 2, both finding rows non-empty, whitened toggle `aria-pressed="true"`, saved JSON has `analysis.whitened.whitening.orders` of length 3 and replays with `reproduced: true`, no page errors), at 1280 px and 390 px widths.
- [ ] **Step 2: Run** — expect failures.
- [ ] **Step 3: Implement**: run both statistics per window with the same seed; render both findings and a two-row tally; the toggle chooses which result draws `#edge-graph` and the hero line; add the Long memory preset and its note; keep every existing id and the v1 schema; replay checks `whitened` only when the record has it.
- [ ] **Step 4: Run** `python -m pytest tests/test_web_window_replay.py tests/test_web_lab_browser.py tests/test_web_csv_browser.py -q` and inspect desktop and mobile screenshots.
- [ ] **Step 5: Commit** `git commit -m "Compare lagged and whitened rooting live in the lab"`

### Task 7: Landing-page evidence card

**Files:**
- Modify: `scripts/sync_site_evidence.py`, `index.html` (evidence block and a new card), `assets/web-demo/script.js`, `assets/web-demo/style.css`
- Test: `tests/test_site_evidence.py`

**Interfaces:**
- Consumes: Task 5's artifact.
- Produces: evidence key `whitened = {memory: [{ar, lagged: {exact, exact_ci, reverse}, whitened: {...}}], random_walk: {lagged, whitened}, supported, total, n_trials}` and card `#whitened-card` with chart `#whitened-chart`.

- [ ] **Step 1: Write failing test** `test_page_shows_the_whitened_study_from_its_artifact` (block contains `whitened`, card text names DRR-WR-001 and links `docs/whitened-rooting.md`).
- [ ] **Step 2: Run** — FAIL.
- [ ] **Step 3: Implement** the builder, card and chart (exact recovery by memory for both statistics with Wilson bands, reverse-edge counts in the caption, "show the numbers" table like the other cards). Run `python scripts/sync_site_evidence.py`.
- [ ] **Step 4: Run** `python -m pytest tests/test_site_evidence.py -q` and `python scripts/sync_site_evidence.py --check` — PASS.
- [ ] **Step 5: Commit** `git commit -m "Show the whitened rooting study on the landing page"`

### Task 8: Documentation

**Files:**
- Create: `docs/whitened-rooting.md`
- Modify: `README.md`, `docs/api.md`, `docs/user-guide.md`, `CHANGELOG.md`, `DRR_LIMITATIONS.md`, `results/expected/README.md`

- [ ] **Step 1:** Write `docs/whitened-rooting.md` from the artifact: idea, algorithm, results tables with denominators, hypotheses and outcomes, limits, replay commands.
- [ ] **Step 2:** README: evidence-table row with the memory and random-walk numbers, `--rooting-method whitened_correlation` in **Analyze your own data**, link from **Choose a workflow**. API and user guide: method value, `whitening_max_order`, `whitening` keys, CLI flag. Changelog and limitations entries.
- [ ] **Step 3:** Run `python -m pytest tests/test_claim_boundaries.py tests/test_site_evidence.py -q` and check every new relative link resolves.
- [ ] **Step 4: Commit** `git commit -m "Document whitened rooting and its evidence"`

### Final verification

- [ ] `python -m pytest -q`, `python -m ruff check .`, `python -m black --check .`, `python -m mypy`, `python -m compileall -q src examples scripts tests`, `node --check` on touched scripts, `python scripts/sync_site_evidence.py --check`.
