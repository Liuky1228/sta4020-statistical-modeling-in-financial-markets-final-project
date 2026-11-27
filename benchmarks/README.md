# Supplementary benchmark — FF3 + GARCH(1,1)

This folder contains a **separate** Fama–French three-factor + GARCH(1,1)
benchmark. It is not part of the final report’s main comparison; it documents an
additional signal/risk pipeline under the same 21-session schedule, `t+1` close
execution, and 10 bp one-way cost.

## Contents

| Path | Purpose |
|---|---|
| `benchmark_ff3_garch/` | FF3 signal construction, rolling betas, GARCH(1,1), constrained portfolio, and 1/N ledger |
| `CSI800_Monthly_Factor_Data_201001_202610(1)/` | Monthly CSI 800 factor file and construction metadata |
| `benchmark_ff3_garch/BENCHMARK_RESULTS.md` | Headline ledger results and caveats |
| `benchmark_ff3_garch/PHASE1_RESULTS.md` | Factor-model validation and IC diagnostics |

## Data requirement

The benchmark reads the same `data/` tree as the main project (repository root):

```text
data/csi800_completion/model_inputs/
data/csi800_completion/downloaded/
data/processed_v1/
```

This repository does not include the data. See [`../docs/DATA.md`](../docs/DATA.md).
The benchmark’s `outputs/` directory is intentionally excluded; running the
scripts will recreate it.

## Headline

| Strategy | Annualised return | Annualised vol | Sharpe | Max drawdown |
|---|---:|---:|---:|---:|
| FF3-fixed + GARCH(1,1) | 1.06% | 22.78% | 0.160 | -45.18% |
| FF3-rolling 60m + GARCH(1,1) | 2.13% | 24.00% | 0.208 | -58.13% |
| 1/N (all CSI 800 members) | 5.06% | 19.77% | 0.349 | -32.84% |

Both FF3 variants are much weaker than 1/N over this sample. See
`benchmark_ff3_garch/BENCHMARK_RESULTS.md` for the full discussion.

## Run

From this `benchmarks/` directory:

```bash
python -X utf8 benchmark_ff3_garch/run_phase1.py
python -X utf8 benchmark_ff3_garch/run_rolling.py
python -X utf8 benchmark_ff3_garch/run_garch.py
python -X utf8 benchmark_ff3_garch/run_benchmark.py --mode both
```

The original constraint note (`benchmark_constraint.docx`) is intentionally not
included in this repository. The constraints match the main project: fully
invested, long-only, 3% stock cap, and a 10 percentage-point industry overweight
limit.
