# Can a queue-imbalance signal cover the spread?

**Result: Not supported.** Across 5,250 held-out stock-by-time decisions, the DRR-conditioned model and the conventional queue model each issued zero trades. Every forecast fell below the preset execution hurdle. Simulated P&L for each was zero. Zero exposure on one afternoon supplies no estimate of profitability conditional on trading.

The source is the full set of five public LOBSTER Level 1 Nasdaq samples from June 21, 2012. Fit a separate ridge model per stock on 1,224 morning decisions, purge the split, then evaluate 1,050 afternoon decisions per stock. The candidate adds one feature to the same baseline: current queue imbalance multiplied by the trailing strength of the imbalance-to-midquote-change relationship. One-second as-of snapshots preserve event order and same-timestamp ties. The forecast target is the five-second change in midpoint following a one-second entry delay.

| Holding-period midquote prediction error (squared cents) | Zero move | Conventional ridge | Ridge with DRR |
| --- | ---: | ---: | ---: |
| AAPL | 54.4745 | 55.5952 | 55.5751 |
| AMZN | 13.3343 | 13.3072 | 13.3634 |
| GOOG | 43.8924 | 43.9168 | 43.9133 |
| INTC | 0.1619 | 0.1574 | 0.1568 |
| MSFT | 0.2393 | 0.2301 | 0.2304 |
| **Pooled** | **22.4205** | **22.6414** | **22.6478** |

The base hurdle is the full displayed spread plus 0.3 cents per share at entry and exit. A buy crosses the ask and exits at the bid. A short crosses the bid and covers at the ask. A second fee scenario charges 0.6 cents per side to the same decisions. A midpoint forecast alone never earns a simulated fill. Both paired net comparisons had adjusted *p* = 1.00. One venue on one historical day cannot establish cross-session robustness, present-day trading costs, fill probability or capacity.

```bash
python -m pip install -e . -c experiments/financial_holdout/requirements.txt
python scripts/run_quote_imbalance.py --data-dir ./results/lobster-samples --fetch --verify
```

Add `--audit-csv ./results/local-quote-audit.csv` to write the complete decision ledger to a new local file. Archive hashes are checked before parsing. Obtain the samples from LOBSTER and retain source terms. The repository includes no raw quotes or row-level market data. [Protocol and archive hashes](protocol.json) · [All aggregate results](summary.json) · [Official samples](https://php.lobsterdata.com/info/DataSamples.php) · [Quote layout](https://php.lobsterdata.com/info/DataStructure.php) · [Queue imbalance research](https://arxiv.org/abs/1512.03492)
