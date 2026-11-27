# FF3 + GARCH(1,1) Benchmark

This folder contains the supplementary FF3 + GARCH(1,1) benchmark code. It does
not modify `data/processed_v1` or any frozen preprocessing output. The data
package is not included in this repository; see `../../docs/DATA.md`.

## Scope

- Return model: Fama-French three-factor model (`MKT`, `SMB3`, `HML`).
- Training: 2010-01 to 2019-12, fixed coefficients.
- Test: 2020-01 to 2026-10.
- Risk model: GARCH(1,1) per stock (implemented in a later phase).
- Portfolio constraints: same as the main project (fully invested, long-only,
  3% stock cap, 10 percentage-point industry overweight). The original
  `benchmark_constraint.docx` is intentionally not included.
- Execution and costs: same schedule and assumptions as the deep model / 1/N
  benchmark (10 bp one-way cost, `t+1` close execution).

## Factor source

`../CSI800_Monthly_Factor_Data_201001_202610(1)/monthly_factors.csv`

Use `MKT`, `SMB3`, `HML`, and `RF`.

- `MKT` is already the CSI 800 total return minus RF.
- Do not subtract RF from `MKT` again.
- `date` is the realized month-end trading date.
- `formation_date` is the preceding month-end used to form portfolios.
- In `yhat_ff3_fixed.parquet`, `date` is the month being predicted and
  `formation_date` is the information date. A backtest decision on date `d`
  should use the latest row with `formation_date <= d`; do not use a row whose
  `date` is after `d`.

## Pipeline

```bash
# Phase 1: monthly returns, fixed FF3 betas, Yhat
python -X utf8 benchmark_ff3_garch/run_phase1.py

# Robustness: 60-month rolling FF3 Yhat
python -X utf8 benchmark_ff3_garch/run_rolling.py

# Phase 2: annual GARCH(1,1) fits and next-day variance forecasts
python -X utf8 benchmark_ff3_garch/run_garch.py

# Phase 3/4: constrained portfolio, ledger and 1/N comparison
python -X utf8 benchmark_ff3_garch/run_benchmark.py --mode both

# Robustness ledger for the rolling variant
python -X utf8 benchmark_ff3_garch/run_benchmark.py --mode ff3 \
  --yhat yhat_ff3_rolling.parquet --tag ff3_rolling
```

## Phase 1

Build monthly CSI 800 stock returns, estimate fixed FF3 betas on 2010-2019,
and produce 2020-2026 `Yhat`.

Outputs:

```text
outputs/monthly_returns.parquet
outputs/ff3_betas_fixed.parquet
outputs/yhat_ff3_fixed.parquet
outputs/factor_premia.csv
outputs/ff3_validation.json
```

See `PHASE1_RESULTS.md` for the validation summary and the interpretation of the
low fixed-FF3 IC. See `BENCHMARK_RESULTS.md` for the full 2020-2026 ledger
results and caveats.
