# Developer Guide

## Repository Layout

```text
src/drr_framework/     Python package
examples/              Runnable research workflows
tests/                 Unit and workflow tests
docs/                  Research, API, and reviewer documentation
data/                  Small checked-in example data
results/expected/      Compact expected outputs
assets/                README and website assets (shared look: web-demo/theme.css)
paper/                 Paper and supplement scaffolding
```

## Local Setup

```bash
python -m pip install -e ".[dev]"
pre-commit install
```

## Quality Checks

```bash
python -m pytest
python -m compileall src examples scripts tests
python -m ruff check .
python -m black --check .
```

`ruff`, `black`, `mypy`, and `pre-commit` are optional development tools exposed
through the `dev` extra. The core package dependencies remain focused on the
research runtime.

## Contribution Principles

- Preserve the scientific intent and caveats.
- Add tests before changing behavior.
- Keep examples deterministic with documented random seeds.
- Prefer small, reviewable changes.
- Do not claim validation, performance, or empirical results that are not
  represented by checked-in evidence.
- In `drr_framework.finance`, follow the house rules in the
  [Quant Lab correctness audit](quant-lab-correctness-audit.md#house-rules-this-audit-adds):
  book P&L only through `simulate_ledger`, build forward labels on the native
  grid before sampling, purge training labels at the test boundary, and give
  every leakage test the power to fail.

## Release Checklist

- Run tests and syntax checks.
- Regenerate expected reproduction artifacts if the benchmark intentionally
  changes.
- Update README, docs, and citation metadata when public APIs or research
  framing changes.
- Confirm community templates and security guidance remain accurate.
- Set the version in `pyproject.toml`, `src/drr_framework/__init__.py`,
  `src/drr_framework/evidence_card.py` and `CITATION.cff`, and date its section in
  `CHANGELOG.md`. `tests/test_release_metadata.py` fails when they disagree.
- Merge, wait for `main` to pass, then publish a GitHub release tagged `v<version>`.
  That starts `.github/workflows/pypi-publish.yml`, which checks the tag, builds the
  package, tries the wheel and uploads it. PyPI never accepts the same version twice.
