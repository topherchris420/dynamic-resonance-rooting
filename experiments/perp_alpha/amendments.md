# Amendments to DRR-PERP-ALPHA-001

The protocol was registered in commit `20d8679`. Each change below was made afterwards and before any study data were analyzed. No development, validation or holdout result had been computed.

## A1. Carry uses the premium index, not funding (2026-12-09)

The provider archives funding rates by month only. The file for the current month appears after the month ends. A forward issuer working from public archives could not compute the registered seven-day funding average before each holding day, so the historical signal could not be reproduced forward. The provider archives the hourly premium index daily. Binance computes funding from that index. Carry is now minus the mean daily premium index over the last seven days, where each day's index is the mean of its hourly closes. Realized funding still enters every return.

## A2. Eligibility checks the premium index, not funding (2026-12-09)

A symbol now needs a daily premium index, from at least 12 hourly closes, on each of the last seven days. Funding events are no longer checked. Premium archives are fetched for the liquidity superset only: symbols ever among the 60 most liquid close-eligible perpetuals. `SignalBook` raises an error if a universe ever reaches beyond that superset.

## A3. Signals use price returns (2026-12-09)

The DRR lead–lag score, betas and the volatility target now use daily price returns instead of funding-adjusted returns. Funding for the current month is unknown at issuance, so funding-adjusted windows would differ between the historical replay and the forward record. P&L, factors and every reported return still deduct funding.

## A4. Missed forward records hold the drifted book (2026-12-09)

`run_book` treats an all-NaN target row as a hold, and it can skip the final liquidation for interim grading. The registered prospective rules already implied both. Historical runs never produce such rows.
