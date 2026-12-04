# DRR-EXT-HYD-001 | Published benchmark and replay

Read [REPORT.md](REPORT.md) for the primary finding, sensitivities, validation and limitations. The frozen [PREREGISTRATION.md](PREREGISTRATION.md) defines every scored arm. The freeze commit is `0f6e75c62c8e4663cec7cb729ba2da1febb7f799` and its parent is the unmodified DRR PR #106 merge `11294d8f839320626e6d0663f84a219aec5f610e`.

## Run

For a byte-verified replay, use the [published results revision](https://github.com/topherchris420/dynamic-resonance-rooting/tree/29d8e590edbf2a57240bea22a9155ceeebdeb198), which contains the frozen source and expected results. The [public protocol freeze](https://github.com/topherchris420/dynamic-resonance-rooting/tree/37b520a5e0c429b47a79632ec5329c8c426851f6) precedes that revision. The maintained copy has formatting-only Python changes for repository CI; they intentionally do not change either historical revision or its checksums. Do not regenerate the registered checksums from the maintained copy.

From a Git clone of this repository, open the byte-verified replay in a separate worktree:

```bash
git worktree add --detach ../drr-hyd-registered 29d8e590edbf2a57240bea22a9155ceeebdeb198
cd ../drr-hyd-registered
```

Use CPython 3.12.16 on CPU. Supply an existing validated ZIP or download it directly from UCI.

```bash
python -m venv .hyd-venv
. .hyd-venv/bin/activate
python -m pip install -r experiments/hydraulic_holdout/requirements.lock
curl --fail --location --retry 2 \
  'https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip' \
  --output uci447.zip
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s experiments/hydraulic_holdout -p test_hydraulic.py -v
python experiments/hydraulic_holdout/run.py --archive uci447.zip --out /tmp/drr-hyd-replay
python experiments/hydraulic_holdout/verify_results.py --archive uci447.zip \
  --actual experiments/hydraulic_holdout/expected --replay /tmp/drr-hyd-replay
```

Use a fresh output directory on each invocation. The runner checks the preregistration, upstream Python sources, recorded scientific runtime, split manifest and dataset integrity before scoring. The separate verifier recomputes scores and intervals from the saved predictions and checks fresh output against every expected artifact. Byte identity was tested on the recorded runtime; platform or binary-library differences can warrant investigation. Acquisition, matrix verification and feature extraction may take several minutes.

## Files

| File | Contents |
| --- | --- |
| `design.py`, `split.csv` | Profile validation, seeded configuration allocation, outer and inner roles, chronological holdout and embargoes |
| `provenance.json`, `freeze.json` | Publisher URLs and file-level digests, complete source/plan and split hash lock |
| `features.py` | Native-rate cycle features, anti-aliased pair alignment and pointwise duplicate audit |
| `inference.py`, `run.py` | Matched model selection, registered comparison, bootstrap and controls |
| `expected/audit.json`, `expected/features.json` | Integrity counts, feature columns and feature-matrix digest |
| `expected/tuning.json` | All candidates and fold scores, selected minimum leaf size and feature count per arm |
| `expected/predictions.csv` | Every scored cycle, configuration, true or control label and prediction |
| `expected/results.json` | All point metrics, per-class recalls, confusion matrices, primary interval and sensitivities |
| `test_hydraulic.py`, `verify_results.py`, `validation.json` | Safeguard tests, independent score checks, replay digests and repository-test results |

The source data are available from the [UCI Machine Learning Repository](https://doi.org/10.24432/C5CW21). See [provenance.json](provenance.json) for attribution and licensing.

## Interpretation limit: acquisition stability

In the official profile annotations, all 756 cycles flagged as potentially transient had the optimal valve setting (100%). Sensor signals could therefore encode acquisition stability as a shortcut even when the flag is not an input. The registered results are unchanged and do not show whether this shortcut contributed to the gain. A stable-only matched comparison would be a follow-up, not a registered result. All four valve settings remain among the stable cycles in each of the 36 cooler, pump, and accumulator combinations.
