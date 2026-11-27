# FF3-Fixed + GARCH(1,1) Benchmark Results

Run date: 2026-11-12  
Period: 2020-01-02 to 2026-11-06  
Execution: `t+1` close, 10 bp one-way cost, historical CSI 800 eligibility

## Headline

| Strategy | Annualized return | Annualized vol | Sharpe | Max drawdown | Total return |
|---|---:|---:|---:|---:|---:|
| FF3-fixed + GARCH(1,1) | 1.06% | 22.78% | 0.160 | -45.18% | 7.20% |
| FF3-rolling 60m + GARCH(1,1) | 2.13% | 24.00% | 0.208 | -58.13% | 14.89% |
| 1/N (all CSI 800 members) | 5.06% | 19.77% | 0.349 | -32.84% | 38.35% |

Both FF3 variants are **much weaker than 1/N** over this sample. This is
consistent with their near-zero/negative cross-sectional IC documented in
`PHASE1_RESULTS.md`.

### Rolling-window definition

`FF3-rolling` is a 60-month rolling variant:

- At each forecast month `t`, use the previous 60 monthly observations
  (`t-60` to `t-1`) to estimate stock betas and factor premia.
- Require at least 36 valid monthly observations.
- No data from month `t` or later is used.
- Everything else (stock universe, GARCH(1,1), constraints, execution, costs)
  is identical to `FF3-fixed`.

Validation:

| Variant | Mean IC | Mean RankIC | Median names/month |
|---|---:|---:|---:|
| FF3-fixed | -0.0089 | -0.0228 | 526.5 |
| FF3-rolling 60m | -0.0036 | -0.0265 | 664.0 |

The 60-month rolling version improves mean IC slightly but not RankIC, and its
portfolio has higher turnover (34.8% vs 17.2% per rebalance) and a deeper
drawdown. A 36-month rolling test was also checked and had worse IC
(-0.0113), so 60 months is the retained rolling variant.

## Portfolio behaviour

- 79 rebalance dates.
- FF3-fixed average holdings: 36.5; average one-way turnover: 17.2%.
- FF3-rolling average holdings: 37.5; average one-way turnover: 34.8%.
- 1/N average holdings: 799.8 (all current CSI 800 members, including
  temporarily untradable names); average one-way turnover: 10.6%.
- 3% cap binds for FF3; 1/N weight is about 0.125% per name.
- Fully invested after the first rebalance; cash weight is essentially zero.
- ES budget: normal-approximation 95% ES, capped at 1.25x the equal-weight
  GARCH(1,1) basket.

## Yearly returns

| Year | FF3-fixed | 1/N |
|---|---:|---:|
| 2020 | 41.20% | 18.63% |
| 2021 | 9.54% | 13.87% |
| 2022 | -18.45% | -15.43% |
| 2023 | -8.60% | -5.20% |
| 2024 | -1.72% | 9.64% |
| 2025 | 16.54% | 24.90% |
| 2026 to 11/06 | -18.82% | -6.71% |

## Interpretation

1. The fixed FF3 return forecast is the main problem. Its cross-sectional IC is
   -0.009 (RankIC -0.023), so the optimizer is selecting on a weak signal.
2. The 3% cap and ES budget keep the portfolio to roughly 36 names, but the
   resulting book is still high-beta/high-vol relative to 1/N.
3. This is a valid **naive linear benchmark**, but it should not be presented
   as a strong traditional benchmark. A future `FF3-expanding` or
   `FF3-rolling` robustness comparator would be more informative.
4. Deep-model comparison is intentionally not included yet because the team has
   not supplied `Yhat`, `h`, `Sigma` or a strategy ledger.

## Outputs

```text
outputs/nav_ff3.parquet
outputs/nav_ff3_rolling.parquet
outputs/nav_1n.parquet
outputs/weights_ff3.parquet
outputs/weights_ff3_rolling.parquet
outputs/trades_ff3.parquet
outputs/trades_ff3_rolling.parquet
outputs/optimizer_diagnostics_ff3.parquet
outputs/optimizer_diagnostics_ff3_rolling.parquet
outputs/performance.csv
outputs/performance.json
outputs/performance_ff3_rolling.csv
outputs/performance_ff3_rolling.json
```
