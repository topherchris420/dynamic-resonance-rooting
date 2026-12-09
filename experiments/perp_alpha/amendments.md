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

## A5. Premium on at least three of the last seven days (2026-12-09)

The first selection run stopped before computing any performance, at the check that the premium superset covers the universe. The premium archive has exchange-wide gaps on 2021-07-01, 2021-07-24 to 27, 2022-10-02, 2023-02-24 and 2026-06-29; on those days BTCUSDT and most other symbols have no hourly premium bars. Under A2, each gap removed most symbols from the universe for a week. Eligibility now needs a daily premium index on at least three of the last seven days, which survives the longest observed gap. Carry averages the days available.

## A6. Fill monthly-archive gaps from daily archives (2026-12-09, after the first selection run)

This is the one change made after a result had been computed. A first selection run on vintage `perp-alpha-2026-11` (bars digest `5564f884…`, premium digest `f6ad5b2c…`) selected `carry+drr@k0.2`, with a validation Sharpe ratio of 0.994 against 0.985 for `carry@k0.5`. Its implementation checks then showed 62 forced exits in development. Most were on 2022-02-26 and 27, when 11 universe members had no bar. The provider's monthly bar files for 48 symbols stop on 2022-02-25, and 49 skip 2022-04-01 and 2022-04-02, but its daily archives hold those days. The 121-consecutive-close rule then dropped SOL, XRP, LUNA, FIL and others from the universe for four months.

The fetcher now requests the daily archive for every date missing inside a symbol's monthly coverage, for gaps of up to 62 days, for bars and for the premium index. Longer gaps are delistings followed by relistings. Funding has no daily archive. Universe position-days with no funding record are counted and charged zero funding: ICPUSDT (245 days from 2021-09-10), TLMUSDT (45), BNXUSDT (22) and TONUSDT (4). Selection was rerun on the corrected vintage under the unchanged rule, and both selections are reported. No holdout date had been loaded by either run.
