# Quantitative research demo on synthetic data

Audit a two-asset rebalance in exact fractions, catch a feature that reads tomorrow’s prices, and compare two volatility forecasts on the same held-out dates. The five price series are generated locally from a fixed seed. The ticker names label simulated assets.

## Run it

Copy this directory on its own or download the `drr-quant-research-demo` artifact from a successful [Python application CI run](https://github.com/topherchris420/dynamic-resonance-rooting/actions/workflows/python-app.yml). From the directory containing `demo.py`, use Python 3.12. On macOS or Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
```

On Windows PowerShell, create the environment with `py -3.12 -m venv .venv` and run the last two commands using `.\.venv\Scripts\python.exe` as the interpreter. Installing dependencies needs a package index or local wheels. Running the example needs only NumPy and pandas and works offline.

```bash
python demo.py > actual.txt
diff -u expected-output.txt actual.txt
python -m pip install -r requirements-test.txt
python -m pytest -q
```

The reference output records opening commission of **1/1001** and rebalancing commission of **1/20020**, both in units of initial capital. The leakage check must accept both trailing features, catch a centered window, and reject an input-blind control. [Expected output](expected-output.txt)

## What the comparison measures

The target at close *t* is the average across assets of their sample return standard deviations over the next five business days. Both ordinary least-squares fits include an intercept, use the same training targets, and make one forecast per test date. Only the feature set changes.

| Forecast inputs known at close *t* | Held-out mean squared error |
| --- | ---: |
| Trailing 20-day volatility | 6.757570686 × 10⁻⁶ |
| Trailing 20-day and 5-day volatility | 7.188635847 × 10⁻⁶ |

The extra feature increased error by about 6.4% on this seed. The generator uses business days from January 2016 through December 2021. After the rolling windows mature, a chronological 60/40 split yields 919 training rows, five purged rows and 617 test rows. The final retained training label ends on August 14, 2019. The first test forecast is dated August 15, 2019.

## What is checked

- **Accounting.** Start with one unit of cash and pay 10 basis points on both buys and sells. Buy equal weights, let one asset rise 10%, hold for one step, then pay to restore equal weights. The demo checks the ledger’s fees, drifted weights and final net asset value against the rational calculation. Four property tests exercise 150 deterministic cases each, including an independent dollar ledger, an independent liquidation calculation, buy-and-hold and self-financing identities.
- **Timing.** Rewriting prices after a cutoff must leave earlier features identical and change a later output. Separate regression cases verify the positive control, the blind control, forward-window endpoints and purging on the native return grid.
- **Matched evaluation.** A separate test reconstructs the features and labels from individual return windows, checks the training and test dates, and reproduces both sets of forecasts with a pseudoinverse.
- **Generator parity.** The repository suite compares every price, return, date and symbol with the original generator across default, reordered and single-asset universes. It also exercises the full backtester and the Qlib matched experiment. From a full, development-installed checkout, run `python -m pytest -q tests/test_quant_correctness.py tests/test_standalone_quant_demo.py`.

## Provenance and limits

This example began with `drr-demo-offline-review.zip` (SHA-256 `302fbc4a1a7ffd0eb5d9baac43fd1bc6c11a5785e164468a1e3c3677583d6c6c`). The generator function, defaults, return calculation and validation come from [the pinned Quant Lab source](https://github.com/topherchris420/dynamic-resonance-rooting/tree/11294d8f839320626e6d0663f84a219aec5f610e/src/drr_framework/finance). The ledger, labels and future-rewrite checks are copies of the corresponding modules. Ten portable regression cases come from [PR #102](https://github.com/topherchris420/dynamic-resonance-rooting/pull/102). The reference liquidation function is MIT-licensed implementation code and runs only on generated inputs here.

The OLS example compares two conventional feature sets on a single simulated path with overlapping targets. It measures forecast error for volatility. It supplies no test of DRR features, trading profitability or alpha. The ledger example assumes proportional commissions, zero cash interest and predetermined fills. Real spreads, impact, liquidity and execution delays are outside its model. Passing a future-rewrite check establishes invariance for the tested outputs, cutoff and perturbations.

The [MIT license](LICENSE) covers the software. All numbers shipped in this folder come from synthetic inputs or the analytical fee example. Market bars, selection outputs, predictions, portfolios and other derived market artifacts are excluded. The original registered studies retain their negative findings and separate terms. [Data and derived-result license](https://github.com/topherchris420/dynamic-resonance-rooting/blob/main/experiments/financial_holdout/DATA_LICENSE.md) · [Registered financial holdout](https://github.com/topherchris420/dynamic-resonance-rooting/blob/main/docs/financial-holdout.md) · [Registered lead–lag breakdown](https://github.com/topherchris420/dynamic-resonance-rooting/blob/main/docs/lead-lag-breakdown.md)
