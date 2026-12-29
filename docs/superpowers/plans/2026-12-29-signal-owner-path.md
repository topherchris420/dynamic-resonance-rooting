# Signal Owner Path Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let a stranger understand DRR, trust it, and run it on their own recording, on the site and at the command line.

**Architecture:** File-reading rules live in one pure function per language (`suggest_settings` in Python, `DRRCSV.suggest` in the browser) held together by a parity test. The home page gains one self-contained module, `first-move.js`, that runs the unmodified engine. Every scoreboard and chart number is copied from saved artifacts by `scripts/sync_site_evidence.py`. A shared `theme.css` carries fonts, colours, header and buttons for all four pages.

**Tech Stack:** Python 3.8+, vanilla JavaScript with no build step, pytest, Node, Playwright.

**Spec:** `docs/superpowers/specs/2026-12-29-signal-owner-path-design.md`

## Global Constraints

- `assets/web-demo/drr-engine.js`, everything under `experiments/`, and `results/expected/` stay byte-identical.
- `analyze_csv(...)` keeps its signature and output; fully specified CLI commands keep their `run_id`.
- Python syntax stays 3.8-compatible; Black and Ruff at line length 100; mypy passes.
- The CSV lab keeps `connect-src 'none'`, `img-src 'none'` and no browser storage; only `font-src 'self'` is added.
- No page requests a third-party host.
- `scripts/check_browser_lab.py` must pass against both this checkout and the current production page, because pull-request CI runs both.
- Lab element ids and the `#lab` and `#evidence` anchors keep working. "Load example CSV" and "Run local analysis" keep their names.
- Colours: ink `#050807`, paper `#e8e9e4`, lime `#c9ff45`, warn `#ff9a6b`. Type: Syne, Manrope, DM Mono.

## Review Focus

- A `time` column in milliseconds (0, 10, 20) must prompt for the rate, never report 0.1 Hz. Tasks 1 and 2.
- A row-number column must not become a signal or a clock. Tasks 1 and 2.
- The largest allowed file with 8 signals must still run with the test on, by lowering the number of shifted copies and saying so. Task 2.
- A true delay longer than the search range must not read as "no link"; the answer states the range and offers a longer search. Task 2.
- Running `drr-analyze file.csv` twice must keep both results. Task 1.

---

### Task 1: One-argument `drr-analyze`

**Files:** Modify `src/drr_framework/csv_analysis.py`, `pyproject.toml`, `requirements.txt`; Test `tests/test_csv_suggestions.py`

**Produces:** `suggest_settings(path: Path, time_column: Optional[str] = None) -> Dict[str, Any]` with keys `columns: List[str]`, `time_column: Optional[str]`, `sampling_rate: Optional[float]`, `skipped: Dict[str, str]`, `rate_note: Optional[str]`, `rows: int`; `default_output_dir(path: Path) -> Path`.

- [ ] Write failing tests: the sample file gives columns `dim_0..dim_2`, `time_seconds`, `200.0`; millisecond, counter, text, constant and irregular columns follow the spec; `main([file])` writes `drr-results/<stem>` and a second run writes `drr-results/<stem>-2`; the one-argument run and the fully specified run have equal `run_id`; a file with no clock exits 2 and names `--sampling-rate`; a 100-row file picks a 64-sample window; `--sampling-rate` alone never attaches a time column.
- [ ] Implement, then run `pytest tests/test_csv_suggestions.py tests/test_csv_analysis.py tests/test_csv_timeline.py`. Expected: all pass.
- [ ] Move `seaborn`, `jupyter` and `notebook` to a `notebooks` extra; run the examples' import tests. Commit.

### Task 2: CSV lab that reads the file for you

**Files:** Modify `assets/web-demo/csv-analysis.js`, `csv-worker.js`, `csv-lab.html`, `csv-lab.js`, `vercel.json`; Test `tests/test_web_csv_suggestions.py`, `tests/test_web_csv_browser.py`

**Produces:** `DRRCSV.suggest(data) -> {columns, time_column, sampling_rate, skipped: [{name, reason}], rate_note, left_out: [name]}`; `DRRCSV.fitSurrogates(rows, channels, maxLag) -> integer` from 19 to 99.

- [ ] Write failing Node tests, including parity with `suggest_settings` over shared fixtures and `fitSurrogates(8192, 8, 4) >= 19` with `validate` accepting the result.
- [ ] Write failing browser tests: a dropped file has signals ticked, the rate filled and 99 copies; `#answer` states the leader and delay; a lag beyond the range offers a longer search that then finds it; a millisecond clock asks for the rate.
- [ ] Implement. Put signals, rate and longest delay in view and the rest in `<details id="expert">`. Commit.

### Task 3: Shared look

**Files:** Create `assets/web-demo/theme.css`, `assets/fonts/*`; Modify `style.css`, `csv-lab.css`, `two-signals.css`, `scripts/templates/two-signals.html`; regenerate `two-signals.html`

- [ ] Self-host Latin subsets of the three families with their OFL licences. Header markup is the same on each page; on phones the nav is a native popover, so it works without scripts.
- [ ] Test in `tests/test_site_pages.py`: no page requests another origin, each page has one `h1`, a header, a description, `og:` tags and an existing preview image, and the phone menu opens and reaches the CSV lab. Commit.

### Task 4: Home page and evidence page

**Files:** Create `assets/web-demo/first-move.js`, `assets/web-demo/evidence.js`, `evidence.html`, `assets/social-card.png`; Modify `index.html`, `assets/web-demo/script.js`, `scripts/sync_site_evidence.py`, `scripts/check_browser_lab.py`; Test `tests/test_site_evidence.py`, `tests/test_first_move.py`, `tests/test_web_lab_browser.py`

**Produces:** `DRRFirstMove.generate(seed) -> {columns, truth}` and `DRRFirstMove.analyze(columns, seed)`; `sync_site_evidence.build_home_evidence()` including `outside_tests: [{id, status, ...numbers}]`.

- [ ] Write failing tests: over fixed seeds the planted leader and exact delay are recovered in at least 95% of linked recordings; every scoreboard status equals its artifact's verdict; the hydraulic row carries the 0.9892 against 0.9713 caveat; choosing an answer shows the delay and slides the trace.
- [ ] Implement. Page order: experiment, your data, live lab, scoreboard, method, closing. Replace the "every number is computed live" claim. Commit.

### Task 5: Words and proof

**Files:** Modify `README.md`, `docs/user-guide.md`, `docs/reproducibility.md`, `docs/developer-guide.md`, `CHANGELOG.md`

- [ ] Update the quick start, run every documented command, run the full suite, Ruff, Black, mypy and `check_browser_lab.py` against this checkout and production, and look at each page at desktop and phone width.
- [ ] Commit, push, open a draft pull request.
