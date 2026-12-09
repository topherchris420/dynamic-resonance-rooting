# Does a predictive signal still deserve weight?

DRR-ALPHA-VAL-001 tests whether a rolling, memory-adjusted lead–lag score improves industry rankings and whether a warning can identify when the score loses value. The primary decision is whether to add that score to a conventional ridge forecast. There are two distinct records of evidence.

| Record | Dates | Status |
| --- | --- | --- |
| Historical monthly rehearsal on 30 U.S. industries | January 2000 to December 2025 | **Not supported** on the registered screen |
| Publicly issued monthly forecasts | January 2027 to December 2031 | **Pending**. January 2027 was timestamped on December 8, 2026, at 21:41:38 UTC |

[Registered protocol](protocol.json) · [Frozen method and historical input hashes](method.json) · [Full historical results](rehearsal.json) · [January forecast and signed timestamp](forecasts/2027-01.json)

## What the historical test found

Each line uses the same 312 monthly outcomes and 10 basis points one way on drift-adjusted turnover. The portfolios start in cash and pay for final liquidation. The alpha estimate is the annualized intercept after adjusting net excess returns for the Fama–French five factors and momentum. The intervals use six-lag Newey–West standard errors.

| Portfolio | Net annual compound return | Six-factor annual alpha | 95% interval for alpha | Mean rank IC |
| --- | ---: | ---: | ---: | ---: |
| Equal weight, 30 industries | 9.58% | −0.89% | [−2.42%, +0.64%] | — |
| Momentum | 9.85% | −2.09% | [−6.47%, +2.29%] | 0.0295 |
| Ridge | 8.47% | −1.84% | [−5.74%, +2.06%] | −0.0008 |
| Unfiltered peer relationships | 8.51% | −1.70% | [−5.73%, +2.33%] | 0.0214 |
| Whitened peer relationships | 8.58% | −1.58% | [−5.58%, +2.42%] | 0.0229 |
| **Adaptive ridge / whitened** | **7.98%** | **−2.43%** | **[−6.36%, +1.50%]** | **0.0044** |

The adaptive model's estimated incremental annual alpha versus ridge was **−0.59%** (95% interval **−2.38% to +1.20%**). Its rank IC improved by 0.0052 versus ridge, but its mean monthly net return fell by 3.48 basis points. All seven prespecified comparisons had Holm-adjusted one-sided *p* = 1.00. Raising costs to 30 bps reduced its annual compound return to 4.06%. On the specified assumptions, a positive equity return was compatible with a negative estimate of alpha.

## What the diagnostics measure

| Research question | Measurement | Historical observation |
| --- | --- | --- |
| Does whitening improve lead–lag prediction? | Each target's Burg autoregressive filter is applied to that target and its peers. Signed four-month-lag correlations rank leading peers. The raw version uses the same sample span. | Mean rank IC was 0.0229 for whitened peers and 0.0214 for raw peers. These are descriptive estimates. |
| How long does a ranking remain useful? | Freeze each ranking and correlate it with relative performance in the holding month and each of the next two months. | Whitened IC was 0.0229, 0.0138 and −0.0009. |
| Does the relationship change by regime? | Classify volatility and trend using only information available at issue time. | Adaptive mean monthly net gain versus ridge ranged from −17.0 bps in high-volatility up months to +11.3 bps in low-volatility up months. Only seven months fell in the low-volatility down group. |
| Does a decay flag anticipate continued weakness? | Flag a change from positive to nonpositive incremental IC across two matured 12-month windows. Compare the subsequent 12-month average with ridge. | Whitened peers subsequently underperformed ridge on IC after 24 of 61 flagged months and 74 of 240 unflagged months. Follow-up windows overlap. The alarm's reliability remains unestablished. |
| Does adaptive selection help? | Blend whitened ranks with ridge only when both recent and full 24-month mean IC gains are positive. | The model blended in 186 of 312 months. It trailed ridge on mean net return in both chronological halves. |

Rank IC is the Spearman correlation between an industry's predicted rank and realized performance across the 30 industries in a given month. Each monthly cross section is one time observation. The paired tests resample entire months in six-month blocks and adjust for seven comparisons. The full results include each industry, calendar year, regime, comparator and gate.

## Run it

Use Python 3.12 and OpenSSL. Run these commands from the repository root. Use a fresh directory for each downloaded data vintage and keep it for independent replay.

```bash
python -m pip install -e ".[econometrics]" -c experiments/financial_holdout/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/run_alpha_validation.py rehearse --data-dir ./results/french-oct2026 --fetch --verify-results
python scripts/run_alpha_validation.py verify --month 2027-01 --ca-file /etc/ssl/certs/ca-certificates.crt
python scripts/replay_alpha_forecast.py --month 2027-01 --data-dir ./results/french-oct2026 --ca-file /etc/ssl/certs/ca-certificates.crt
python scripts/run_alpha_validation.py forward --data-dir ./results/french-latest --fetch --ca-file /etc/ssl/certs/ca-certificates.crt
```

The CA path above is the Debian/Ubuntu system trust bundle. Pass your platform's trusted bundle where it differs. The historical replay accepts the registered October 2026 source ZIPs or an update whose entire used data slice, including headers and dates, hashes identically. The provider can revise returns. A materially revised vintage requires a new study label or the original inputs. The repository distributes the aggregate findings and predictions. Reviewers should obtain and retain the source archives directly. [French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) · [Industry construction](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library/det_30_ind_port.html) · [Industry momentum research](https://www.aqr.com/insights/research/journal-article/do-industries-explain-momentum)

## How a forward claim is earned

1. The issuer reads returns only through month *t* minus four. It fits direct four-month relationships on 120 trailing months. The model can use only previously available outcomes to decide whether the whitened signal receives weight. Each monthly record includes scores, the complete portfolio weights, selection state, input archive hash and the registered method digest.
2. The issuer sends a SHA-256 digest to DigiCert's RFC 3161 service and verifies the signed response. The receipt must fall within the calendar month preceding the holding month. The grading command rejects a changed payload, wrong slot or incompatible method. A timestamp proves when the bytes existed. Public posting before the holding month is a separate requirement that prevents choosing between private timestamped candidates after the fact. [Timestamp service](https://knowledge.digicert.com/general-information/rfc3161-compliant-time-stamp-authority-server)
3. The designated public ledger branch is `research/alpha-forecast-ledger`. The January seed is also preserved in the registration PR. The [monthly workflow](../../.github/workflows/alpha-forecast.yml) appends each next forecast on that branch after the workflow reaches the default branch. It retries on three scheduled dates, reuses existing receipts and cannot replace a slot. Monitor missed GitHub runs and data availability. A missed month remains in the ledger assessment.
4. Once outcomes arrive, grade the ledger branch's `experiments/alpha_validation/forecasts` directory with `forward --ledger PATH`. This scores saved weights directly, reports the uninterrupted prefix and withholds the final comparison until all 60 months have verified receipts and outcomes. Independently check public posting chronology and uniqueness before interpreting the final verdict.

The January 2027 record used data through September 2026. The most recent 12-month whitened-minus-ridge rank IC was −0.1175, so the fixed rule assigned the forecast entirely to ridge. The prior 12-month average was already negative, so this was continued underperformance and did not trigger a new decay flag.

The historical portfolios use revised research series. A four-month information lag reduces publication-timing risk, but actual point-in-time constituent histories and tradable replication costs are unavailable here. The 10/30 bps scenarios cover portfolio-level turnover. They omit trading within each industry basket, execution shortfall and capacity. Comparisons outside the registered family, including alarm frequencies, are descriptive. The [separate quote-execution experiment](../quote_imbalance/) addresses a different horizon and the [original BTC/ETH holdout](../financial_holdout/) keeps its original outcome.
