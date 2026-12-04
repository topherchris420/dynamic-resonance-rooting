# DRR-EXT-HYD-001 | Private execution and replay

Read [REPORT.md](REPORT.md) for the primary finding, sensitivities, validation and limitations. The frozen [PREREGISTRATION.md](PREREGISTRATION.md) defines every scored arm. The freeze commit is `0f6e75c62c8e4663cec7cb729ba2da1febb7f799` and its parent is the unmodified DRR PR #106 merge `11294d8f839320626e6d0663f84a219aec5f610e`.

## Run

From the repository root, use CPython 3.12.16 on CPU. In an unpacked review ZIP, the root README gives the command to reconstruct the working tree from the private Git bundle. Supply an existing validated ZIP or download it directly from UCI.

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
