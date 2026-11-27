# Data sources, layout, and reconstruction

This repository contains **code and the final report**, not the raw or processed
data. The original data package is approximately **6.2 GB**, contains commercial
RQData extracts, and is not redistributed here.

Data cutoff: **2026-11-06** (Asia/Shanghai).

---

## 1. Sources

| Source | Contents | Role in the project |
|---|---|---|
| Instructor package | 17 original files: adjusted prices, monthly returns and capitalisation, daily trading activity, a monthly CSI 500 mask, industry and trading lists, factors, and a risk-free series | Course-provided baseline data and cross-checks |
| Group RQData supplement | Daily historical membership, calendar, raw OHLC, volume/amount, adjustment factors, price limits, ST/suspension flags, security life cycles, dated industries, corporate actions, financial-statement versions, benchmarks, and a three-month government-yield proxy | Main daily inputs for the final model |
| Integrated model panel | Raw closes × dated adjustment factors; labelled OHL reconstructions; RQData-supplemented capitalisation | One consistent adjusted-price basis and causal valuation inputs |

The original monthly factor packages, the static industry map, and the
instructor risk-free file were audited but are **not** substituted for the dated
daily inputs in the final model.

---

## 2. Expected directory layout

Place the data package at the repository root so the code can find it:

```text
data/
├── csi800_completion/
│   ├── downloaded/                 # calendar, membership, raw OHLC slices, adjustment events
│   └── model_inputs/               # daily panels, industry intervals, benchmarks, risk-free proxy
├── preprocessing_supplement/
│   └── raw/                        # status/price backfills, dividends, splits, share transformations
├── rqdata_extension/
│   ├── baseline/                   # RQData baseline extracts
│   ├── increment/                  # post-baseline increments
│   └── linked/                     # linked market cap, turnover, long-history series
├── preprocessing_audit_20261109/
│   ├── financial_versions_clean.parquet
│   └── ...                         # audit outputs and readiness tables
└── processed_v1/                   # built by scripts/run_preprocessing.py
    ├── matrices/                   # adjusted prices, volumes, features40.npy, eligibility, ...
    ├── features/                   # annual 40-feature panels
    ├── company/                    # PIT company features and industry
    ├── samples/                    # labels, prior targets, validity flags
    ├── scalers/                    # annual S1/S2/S3 and quarterly risk scalers
    ├── splits/                     # annual manifests and origin calendar
    ├── execution/                  # 21-session rebalance schedule
    └── risk/                       # risk execution inputs
```

The original handover package also contains `MANIFEST.json` with 523 file-level
entries and 280 SHA-256 checks. A copy is included as
[`DATA_MANIFEST.json`](DATA_MANIFEST.json).

---

## 3. Rebuild

Install the preprocessing dependencies (the full environment is in
`requirements.txt`):

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Then run the causal preprocessing pipeline:

```bash
python -X utf8 scripts/run_preprocessing.py --stages all
```

Stage order:

```text
market → features → company → samples → splits → risk → validate
```

`run_preprocessing.py` writes `data/processed_v1/run_manifest.json` with the
configuration hash, code hashes, and pipeline status. It does **not** fit any
return, risk, or portfolio model.

To rebuild only one stage:

```bash
python -X utf8 scripts/run_preprocessing.py --stages features
```

---

## 4. Key preprocessing rules

- Positive, finite prices and dated adjustment factors only.
- 252 aligned sessions of history; at least 80% genuine quotes; at least 80%
  feature coverage at the origin and across the 126-session input.
- Rolling moments require at least 80% valid observations.
- Standardised missing cells are set to zero **and** a separate missing mask is
  retained.
- Standardised return inputs are clipped at ±8 standard deviations; risk
  covariates at ±4.
- Financial statements become available only on the first exchange session
  strictly after their information date; maximum report age is 550 calendar days.
- Market capitalisation has a maximum age of 93 calendar days and an explicit
  `UNKNOWN` industry category is retained.
- Suspension resumption gaps are recorded separately from one-session returns.
- S3 labels require genuine entry and exit quotes; inference eligibility uses
  observations through the decision date only.

The exact constants are in [`../config/preprocessing_v1.json`](../config/preprocessing_v1.json).

---

## 5. Licensing

RQData is a commercial data service. The raw extracts are **not** included in
this repository and must not be redistributed without a licence. The instructor
data package is also subject to the course’s own terms. The code and report are
provided for academic review only.
