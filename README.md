# STA4020 — Statistical Modeling in Financial Markets
## Forecasting and Managing Risk in the CSI 800

Course project for **STA4020 Statistical Modeling in Financial Markets** (Fall 2026).

The project studies a single question from three angles:

> Can a deep return-forecasting model, combined with a dynamic risk model and a
> constrained portfolio optimizer, outperform a naive 1/N benchmark out of sample
> after realistic trading costs?

The strategy operates on the historical union of **CSI 300 + CSI 500** constituents
(the CSI 800 universe). It forecasts 21-session arithmetic returns, estimates daily
conditional variance and joint tail risk, constructs long-only portfolios under an
expected-shortfall budget, and evaluates the resulting net-of-fee performance against
1/N using rolling/expanding out-of-sample windows.

📄 **Final report:** [`report/sta_model_in_fin_market_report.pdf`](report/sta_model_in_fin_market_report.pdf)

---

## Research questions

1. **Return modelling.** Does a prior-anchored Transformer add incremental
   predictive information beyond a linear ridge built from the same 126-day
   history, missing-data masks, and financial priors?
2. **Risk modelling.** Does dated company information improve daily conditional
   variance and tail-risk calibration beyond ordinary GARCH?
3. **Portfolio construction.** Can the combined return/risk system beat 1/N after
   costs, and what explains the difference?

---

## Headline results

### Return-forecast diagnostics

Cross-sectional IC and RankIC of the 21-session arithmetic return forecasts:

| Period / forecast | IC | RankIC | MSE | MAE |
|---|---:|---:|---:|---:|
| Development 2018–2019 / deep | 0.0586 | 0.0711 | 0.014134 | 0.08715 |
| Primary test 2020–2025 / deep | **0.0463** | **0.0709** | 0.015488 | 0.08505 |
| 2026 confirmation / deep | 0.1190 | 0.1549 | 0.018912 | 0.09570 |
| Primary / historical mean | 0.0155 | 0.0007 | 0.015254 | 0.08628 |
| Primary / current-day ridge | 0.0288 | 0.0494 | 0.015073 | 0.08650 |

The deep model produces 1,666,265 stock-date forecasts from 2018 to 2026.

### Primary test, 2020–2025 (net of fees, annualised)

1,454 daily returns. Execution at the next close, 10 bp one-way cost.

| Strategy | Net return | Ann. volatility | Sharpe | Max drawdown |
|---|---:|---:|---:|---:|
| 1/N | 7.49% | 19.70% | 0.373 | 32.19% |
| Alpha only | 12.60% | 21.31% | 0.578 | 32.01% |
| GARCH-X + deep signal | **9.45%** | **17.41%** | **0.501** | **30.26%** |

The main model earned 1.96 percentage points more than 1/N with 2.29 points less
annualised volatility and a 1.92-point smaller maximum drawdown. The paired 95%
block interval for the Sharpe difference is **[-0.238, 0.546]**, which includes zero.

### 2026 confirmation, through 6 November 2026

203 daily returns; the account continues from the 2020 test account.

| Strategy | Net return | Ann. volatility | Sharpe | Max drawdown |
|---|---:|---:|---:|---:|
| 1/N | -6.21% | 19.47% | -0.375 | 19.78% |
| GARCH-X + deep signal | **15.31%** | **13.89%** | **1.255** | **10.48%** |

The 2026 window is short and inherits holdings from 2020–2025, so it is reported
as confirmation rather than as independent evidence of an unconditional edge.

### What does the deep signal add?

After removing the linear component of a matched-history ridge forecast, the
deep forecast residual still has positive incremental IC:

| Linear component removed | Mean incremental IC | Paired 95% interval |
|---|---:|---:|
| History ridge (MSE-selected) | 0.03507 | [0.01858, 0.05102] |
| History ridge (RankIC-selected) | 0.03642 | [0.01201, 0.06054] |

This supports additional return information beyond the fitted linear controls,
but does **not** identify a specific nonlinear economic mechanism.

---

## Methodology

### 1. Data and universe

- **Universe:** historical union of CSI 300 and CSI 500 constituents.
- **Panel:** 4,396 exchange sessions from **6 October 2008** to **6 November 2026**,
  1,921 distinct securities.
- **Sources:**
  - Instructor package: adjusted prices, monthly returns/capitalisation, daily
    trading activity, CSI 500 mask, industry/trading lists, factors, risk-free series.
  - Group RQData supplement: daily historical membership, calendar, raw OHLC,
    volume/amount, adjustment factors, price limits, ST/suspension flags, security
    life cycles, dated industries, corporate actions, financial-statement versions,
    benchmarks, and a cash-rate proxy.
- **Adjusted prices** are rebuilt from raw closes and dated adjustment factors, so
  the adjustment basis is consistent across time.
- **Return predictors use only prices and trading activity.** Dated company
  information is reserved for the risk model.
- **Point-in-time discipline:** financial statements are used only after their
  availability date; the maximum report age is 550 calendar days, and the maximum
  market-cap age is 93 days.

See [`docs/DATA.md`](docs/DATA.md) for the full data layout and reconstruction
instructions.

### 2. Return model (S1 → S2 → S3)

The model predicts the **21-session arithmetic return** from close `t+1` to close
`t+22`, using a 126-session history ending at close `t`.

**40 daily predictors** (28 stock-specific + 12 market-wide):

- momentum (1, 5, 10, 21, 63, 126 sessions),
- volatility (5, 21, 63, 126) and 21-session downside volatility,
- moving-average deviations, intraday return, high/low range, overnight gaps,
- relative volume/amount, volume dispersion, Amihud illiquidity,
- drawdowns, relative momentum, market beta/correlation, close position,
- CSI 800 total-return index returns/volatility,
- cross-sectional dispersion, breadth, average stock volatility, average pairwise
  correlation, pool amount relative to its 21-session mean.

**S1 — financial prior.** An annual expanding-window ridge predicts eight realised
descriptors (return, volatility, drawdown, and market-relative excess return at
5- and 21-session horizons). The eight predictions plus eight historical residual
scales form a **16-dimensional prior**. S1 is fitted only on labels that end before
the forecast year.

**S2 — prior-anchored latent revision.** A student encoder sees 126 rows of
standardised features with a separate missingness projection. A teacher encoder
sees the 21 realised future feature rows only during training. Both use four
128-wide Transformer blocks, eight attention heads, and 512-wide feed-forward
layers. The anchor maps the 16-dimensional prior to a 128-dimensional latent; the
revision branch predicts the standardised displacement between the teacher
representation and the anchor. Stop-gradient and EMA targets prevent the revision
objective from moving the teacher or the stable anchor.

**S3 — nonlinear readout.** The S2 representation is frozen. A 312-dimensional
descriptor (40 input means + 16 prior + 128 anchor + 128 revision) is passed
through `LayerNorm → Linear(256) → GELU → Dropout(5%) → Linear(1)`. Training uses
date-equal-weight MSE on the arithmetic return.

**Protocol.** Annual expanding-window refits. The fit for year `y` uses training
labels ending strictly before 1 January `y`. Development (2018–2019) selects one
S2 epoch and two S3 epochs, each capped at 1,000 updates. The primary test is
2020–2025; 2026 is a confirmation period. No checkpoint is selected using that
forecast year’s outcomes.

### 3. Risk model

Daily conditional variance is modelled separately from the return forecast:

```
r_{i,s} = sqrt(h_{i,s}) · ε_{i,s}
τ_{i,s} = exp(clip(a_g + θ' z_{i,s-1}, -12, 12))
h_{i,s} = (1 - α_g - β_g) τ_{i,s} + α_g r²_{i,s-1} + β_g h_{i,s-1}
```

- Six dated company features: log market cap, debt/assets, trailing ROE, trailing
  operating cash flow / average assets, year-over-year asset growth, and the
  standard deviation of quarterly ROA over up to eight quarters.
- Within-industry standardisation plus missingness flags, and a leverage ×
  financial-sector interaction.
- 1,260-session parameter window, 252-session burn-in, quarterly refits.
- Variants: **GARCH**, **GARCH-X**, **GJR**, **GJR-X**.

**Joint risk.** Pairwise Kendall tau-b on trailing 252 innovation dates is
transformed to elliptical latent correlations, shrunk 75% toward a constant
correlation target, repaired to positive semidefiniteness, and passed through a
Student-t copula with 30 degrees of freedom. 10,000 simulated paths produce
21-session arithmetic scenario returns; portfolio covariance comes from those
scenario returns, not from the latent copula matrix.

**Tail and stress.** A generalised Pareto model is fitted to pooled industry
standardised losses above the trailing 95th percentile. Separate stresses apply
market shocks of -5%, -10%, and -20%, replay historical shocks, or apply a 2%
extra discount to illiquid stocks.

### 4. Portfolio construction and execution

A long-only mean-variance allocation with a common expected-shortfall budget:

```
max_w   μ'w - (λ/2) w'Σw - 0.001 ||w - w_prev||_1 - 10η
s.t.    Σ_i w_i = 1
        0 ≤ l ≤ w ≤ u
        G w ≤ max(G w_EW + 0.10, G l)
        ES_95[-w'(R - R̄)] ≤ 1.25 · ES_GARCH,95(w_EW) + η
```

- Signal calibration: a single non-negative cross-sectional slope fitted only on
  complete 2018–2019 labels (main slope 0.2778).
- Risk aversion `λ = 2`, selected in development from `{2, 10, 50}`.
- Stock cap 3%; industry exposure at most equal-weight industry weight + 10
  percentage points; top-150 candidate set plus held names and five eligible names
  per industry.
- Rebalance every 21 sessions; a daily risk monitor can trigger an early decision
  after a five-session cooldown (risk ratio > 1.35 → 2× risk aversion; cash > 3%;
  concentration > 4.5% or 1.5× the normal cap).
- Execution at the next close with 10 bp one-way costs, price-limit/ST/suspension
  checks, corporate-action conversion, and explicit stale-mark flags.

### 5. Performance evaluation

- Forecast diagnostics: cross-sectional IC, RankIC, MSE, and MAE by date.
- Portfolio performance: annualised net return, annualised volatility, Sharpe
  ratio, and maximum drawdown, compared with 1/N on identical dates and with the
  same execution rules.
- Risk diagnostics: QLIKE, Kupiec unconditional coverage, Christoffersen joint
  coverage, and an FZ0 joint VaR/ES loss.
- Economic attribution: quarterly P&L decomposition from executed trade records,
  plus one defensive case, one rising-market case, and one counterexample.
- Robustness: matched-history linear controls, signal substitution under fixed
  GARCH-X, and 8-year / 5-year rolling training windows.

---

## Repository layout

```text
.
├── README.md
├── requirements.txt
├── config/                         # All model, risk, portfolio, and figure configs
├── scripts/
│   ├── preprocessing/              # Causal data pipeline: panel, features, PIT company data
│   ├── return_model/               # S1 ridge prior, S2 Transformer, S3 readout
│   ├── risk_model/                 # GARCH-X / GJR, copula, EVT, VaR/ES evaluation
│   ├── portfolio_model/            # Optimizer, scenario covariance, execution ledger
│   ├── analysis/                   # Linear controls, rolling windows, attribution, reports
│   ├── run_preprocessing.py        # Build data/processed_v1
│   ├── run_return.py               # Run S1 → S2 → S3 → evaluation
│   ├── build_figure_atlas.py       # Rebuild the report figure atlas
│   ├── figure_style.py
│   └── ...
├── output/pdf/STA4020_report_source/   # Report generator (no model execution)
├── outputs/full_history_20261110/      # Delivery packaging helper
├── report/
│   └── sta_model_in_fin_market_report.pdf
├── docs/
│   ├── DATA.md                     # Data sources, expected layout, rebuild steps
│   └── DATA_MANIFEST.json          # File-level SHA-256 manifest of the data package
└── benchmarks/
    ├── README.md
    ├── benchmark_ff3_garch/        # Supplementary FF3 + GARCH(1,1) benchmark
    └── CSI800_Monthly_Factor_Data_201001_202610(1)/
```

---

## Data availability

The full raw/preprocessed data package is **not included** in this repository.
It is approximately **6.2 GB**, contains commercial RQData extracts, and exceeds
GitHub’s file and repository limits. The code expects the following layout:

```text
data/
├── csi800_completion/
├── preprocessing_supplement/
├── rqdata_extension/
├── preprocessing_audit_20261109/
└── processed_v1/
```

`data/processed_v1/` is the modelling input produced by
`scripts/run_preprocessing.py`; it contains the aligned matrices, 40-feature
panel, samples/labels, annual scalers, company features, and risk/execution
inputs.

See [`docs/DATA.md`](docs/DATA.md) for the data dictionary, provenance, and
rebuild steps. The original data package’s file-level SHA-256 manifest is in
[`docs/DATA_MANIFEST.json`](docs/DATA_MANIFEST.json).

> **Licensing note:** RQData is a commercial data service. Raw extracts are not
> redistributed here. Users must obtain their own licence and rebuild the panel
> locally.

---

## Reproducing the project

### Environment

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The return model requires a CUDA-capable GPU. The preprocessing pipeline was
verified with Python 3.14.3, NumPy 2.4.4, pandas 2.3.3, and pyarrow 23.0.1; the
deep model was trained with PyTorch/CUDA.

### Pipeline

```bash
# 1) Rebuild processed data (requires data/; see docs/DATA.md)
python -X utf8 scripts/run_preprocessing.py --stages all

# 2) Return model: S1 priors, baselines, S2/S3 training, evaluation
python scripts/run_return.py --stage all

# 3) Risk model: marginals, copula, stress, evaluation, report
PYTHONPATH=scripts python -m risk_model.run

# 4) Portfolio construction, execution ledger, and 1/N comparison
PYTHONPATH=scripts python -m portfolio_model.run --stage all
```

The `risk_model/run.py` and `portfolio_model/run.py` entry points were developed
on Windows and use `ctypes.WinDLL` plus a local `.venv-return` interpreter for
GPU stages. On macOS/Linux, run the individual modules directly or adapt the
process bootstrap; the model code itself is platform-independent.

### Tests

The mathematical and accounting tests use synthetic data and do not require the
full data package:

```bash
PYTHONPATH=scripts python -m unittest return_model.test_return
PYTHONPATH=scripts python -m unittest risk_model.test_risk
PYTHONPATH=scripts python -m unittest risk_model.test_joint
PYTHONPATH=scripts python -m unittest risk_model.test_evaluate
PYTHONPATH=scripts python -m unittest portfolio_model.test_models
PYTHONPATH=scripts python -m unittest portfolio_model.test_ledger
```

### Report

The report is generated from frozen artifacts, not from a model run:

```bash
python output/pdf/STA4020_report_source/build_report.py
```

It expects the project data/artifacts and the Times New Roman font family used by
the original report. The final PDF is checked in at
[`report/sta_model_in_fin_market_report.pdf`](report/sta_model_in_fin_market_report.pdf).

---

## What is not included

To keep the repository reproducible and within GitHub limits, the following are
intentionally excluded:

- the 6.2 GB raw/preprocessed **data** package;
- trained model weights and encoded caches;
- backtest NAV, trade, and scenario caches;
- `.docx` files (including the original constraint note);
- all PDFs except `report/sta_model_in_fin_market_report.pdf`;
- environment-specific data-download/audit scripts that depend on local drives,
  SSH hosts, or RQData credentials.

The core research code, configs, report source, tests, and the final report PDF
are included.

---

## Important caveats

The report is deliberately explicit about what the results do and do not show:

- **Single seed.** All results use one fixed random seed; there is no seed
  robustness analysis.
- **Not an untouched holdout.** The linear controls, signal-substitution test, and
  rolling-window experiment were designed after earlier test results had been
  observed. Chronological forecast isolation is enforced, but the overall research
  process is not a pristine holdout.
- **2026 is short.** The confirmation period has 203 daily returns and continues
  the 2020 account; it is not independent evidence.
- **Risk controls have a cost.** The alpha-only ablation earned 12.60% annualised
  at 21.31% volatility, versus 9.45% at 17.41% for the main strategy. Tighter risk
  control reduced volatility and drawdown but also reduced return and Sharpe.
- **GARCH-X is not reliably better than GARCH.** The primary-test QLIKE improvement
  is -0.000400 (HAC p = 0.282); in 2026 it is worse (+0.001157, p = 0.037).
- **Sharpe intervals include zero.** The main paired Sharpe difference versus 1/N
  is [-0.238, 0.546]. The linear-control and window comparisons also have intervals
  that include zero.
- **A plain sample-covariance MVO baseline is not reported.** The risk comparison
  focuses on GARCH-family models and the 1/N benchmark rather than a
  sample-covariance portfolio.

These caveats are part of the project’s conclusion, not footnotes to hide.

---

## Supplementary benchmark

`benchmarks/benchmark_ff3_garch/` contains a separate **Fama–French three-factor
+ GARCH(1,1)** benchmark. It is not part of the final report’s main comparison; it
documents an additional signal/risk pipeline under the same execution and cost
assumptions. See [`benchmarks/README.md`](benchmarks/README.md).

---

## Citation

If you reference this project, please cite the final report:

```text
STA4020 Project Group (2026).
Forecasting and Managing Risk in the CSI 800.
Final report, STA4020 Statistical Modeling in Financial Markets, Fall 2026.
```

The report’s reference list includes the course guideline, RQData documentation,
the prior-anchored representation paper (arXiv:2610.07006), and the GARCH, GJR,
copula, EVT, VaR/ES, and QLIKE literature.

---

## Acknowledgements

- Course instructor and TA for the STA4020 project guideline and the
  instructor-supplied data package.
- Ricequant RQData for the historical membership, market data, company
  information, and benchmark extracts used in the research.

---

## License

No open-source licence is granted for this coursework submission. The code and
report are provided for academic review. RQData extracts and any third-party data
remain subject to their original licences and are not redistributed here.
