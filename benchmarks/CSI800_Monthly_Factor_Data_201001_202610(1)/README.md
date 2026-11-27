# CSI 800 Monthly Factor Data

202 completed months from January 2010 through October 2026.
All return columns are decimal returns. For example, 0.01 represents 1%.

- FF3 columns are MKT, SMB3 and HML.
- FF5 columns are MKT, SMB5, HML, RMW and CMA.
- RF is the monthly compounded risk-free proxy. MKT is the CSI 800 total return less RF.
- date is the realized factor month-end trading date. formation_date is the preceding month-end trading date used to form portfolios.
- construction.json records the sorting, weighting, financial disclosure, valuation and source rules.
- formation_coverage.csv records monthly formation coverage, including missing financing interest detail.

These are Fama-French-style factors constructed for the historical CSI 800 universe.
