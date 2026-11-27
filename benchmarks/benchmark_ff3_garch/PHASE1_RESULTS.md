# Phase 1 Results: Fixed FF3 Return Forecast

## Specification

- Factor file: `CSI800_Monthly_Factor_Data_201001_202610(1)/monthly_factors.csv`
- Factors: `MKT`, `SMB3`, `HML`; `RF` for excess returns.
- Training: 2010-01-29 to 2019-12-31, fixed coefficients.
- Test: 2020-01-23 to 2026-10-30.
- Stock returns: monthly returns from adjusted close, consecutive months only.
- Universe: historical CSI 800 membership at each formation date.
- Beta estimation: OLS with intercept, minimum 36 monthly observations.
- Expected factor premia: training-period mean, frozen for the test period.
- `Yhat` includes the estimated alpha and the previous month's RF.

## Outputs

| File | Rows | Content |
|---|---:|---|
| `outputs/monthly_returns.parquet` | 176,832 | date, symbol, monthly return, adjusted close |
| `outputs/ff3_betas_fixed.parquet` | 1,156 | fixed FF3 alpha/betas and fit diagnostics |
| `outputs/yhat_ff3_fixed.parquet` | 44,002 | 82 monthly cross-sections of `Yhat` |
| `outputs/factor_premia.csv` | 3 | frozen training-period factor means |
| `outputs/ff3_validation.json` | - | summary and monthly IC details |

## Validation summary

| Metric | Value |
|---|---:|
| Beta rows | 1,156 |
| Median training months per stock | 86 |
| Test months | 82 |
| Median names per month | 526.5 |
| Mean IC | -0.0089 |
| Mean RankIC | -0.0228 |
| Mean MSE | 0.01365 |
| Mean MAE | 0.08169 |

## Interpretation

The fixed FF3 model has **near-zero to slightly negative cross-sectional predictive
power** over 2020-2026. This is not a data-alignment bug:

- `MKT + RF` matches the CSI 800 total-return index exactly.
- A diagnostic using the same fixed betas but **realized** factor returns has
  positive IC around 0.16, so the betas themselves carry factor exposure
  information.
- The weakness comes from freezing the factor premia at their 2010-2019 mean:
  the resulting cross-sectional expected returns do not line up with the
  time-varying factor returns in 2020-2026.

This makes `FF3-fixed` a deliberately **naive linear benchmark**. It is useful
as a lower-bound comparator, but it may make the deep model look stronger than
it would against a better-specified traditional model.

Recommended additional robustness comparator (later, not part of this phase):

- `FF3-expanding`: re-estimate betas and factor premia annually using only data
  available before each forecast year.
- `FF3-rolling`: 36- or 60-month rolling betas and factor premia.

The fixed version remains the requested main benchmark and is frozen in
`config.py`.
