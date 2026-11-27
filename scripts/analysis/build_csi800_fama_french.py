"""Build monthly CSI 800 Fama–French-style returns with dated formation inputs."""

import numpy as np
import pandas as pd

from backtest_three_factor import ROOT, core

OUT = ROOT / "data/ff_csi800"
BASE_ACCOUNTS = ROOT / "data/company_risk_inputs/raw/company_financial_versions.parquet"
SUPPLEMENT = OUT / "annual_ff_financial_versions.parquet"
MARKET_CAP = ROOT / "data/rqdata_extension/linked/mcap_monthly_extended.parquet"
MARKET_INDEX = ROOT / "data/csi800_completion/model_inputs/benchmark_total_return_indices.parquet"
CASH = ROOT / "data/csi800_completion/model_inputs/risk_free_proxy_daily.parquet"
KEY = ["order_book_id", "quarter", "info_date", "if_adjusted", "rice_create_tm"]


def accounts_as_of(annual, fiscal_year, decision, ids):
    rows = annual.loc[annual.info_date.lt(decision) & annual.year.isin([fiscal_year, fiscal_year - 1])]
    latest = rows.drop_duplicates(["order_book_id", "year"], keep="last").set_index("order_book_id")
    return tuple(latest[latest.year.eq(year)].reindex(ids) for year in (fiscal_year, fiscal_year - 1))


def legs(size, characteristic, cap, returns):
    valid = np.isfinite(characteristic) & np.isfinite(size)
    cutoffs = np.quantile(characteristic[valid], [.3, .7])
    bucket = np.searchsorted(cutoffs, characteristic, side="right")
    values = np.empty((2, 3))
    counts = np.zeros((2, 3), dtype=int)
    for i in range(2):
        for j in range(3):
            group = valid & (size == i) & (bucket == j)
            counts[i, j] = group.sum()
            if counts[i, j] < 5:
                raise ValueError(f"Thin size/characteristic cell {i}/{j}: {counts[i, j]}")
            values[i, j] = np.average(returns[group], weights=cap[group])
    return values, counts


def monthly_security_returns(data, start, end, eligible):
    initial = data.a("adjusted_close")[start].astype(float)
    terminal = data.a("valuation_adjusted_close")[end].astype(float).copy()
    events = {data.ids[event["old"]]: event for event in data.events
              if event["old"] in data.ids and data.cal[start] < pd.Timestamp(event["effective"]) <= data.cal[end]}
    fallbacks = []
    for stock, event in events.items():
        if not eligible[stock]:
            continue
        effective = data.cal.searchsorted(pd.Timestamp(event["effective"]))
        successor = data.ids.get(event["new"])
        quotes = np.flatnonzero(data.a("observed")[effective:end+1, successor]) if successor is not None else []
        if len(quotes) and not event.get("external_unquoted", False):
            raw = data.a("raw_close")[effective + quotes[-1], successor]
            terminal[stock] = data.a("factor")[effective-1, stock] * event["ratio"] * raw
        else:
            terminal[stock] = data.a("valuation_adjusted_close")[effective-1, stock]
            fallbacks.append({"symbol": data.symbols[stock], "method": "last predecessor mark pending delivery"})
    for stock in np.flatnonzero(eligible & ~np.isfinite(terminal)):
        marks = data.a("valuation_adjusted_close")[start:end+1, stock]
        terminal[stock] = marks[np.flatnonzero(np.isfinite(marks))[-1]]
        fallbacks.append({"symbol": data.symbols[stock], "method": "last finite mark; terminal price missing"})
    result = np.divide(terminal, initial, out=np.full_like(terminal, np.nan), where=initial > 0) - 1
    assert np.isfinite(result[eligible]).all() and (result[eligible] >= -1).all()
    return result, fallbacks


def build(data):
    base = pd.read_parquet(BASE_ACCOUNTS)
    base = base.loc[base.quarter.str.endswith("q4"), KEY + ["equity_parent_company", "total_assets", "operating_revenue"]]
    extra = pd.read_parquet(SUPPLEMENT)
    manifest = core.read(OUT / "export.json")
    assert core.sha256(SUPPLEMENT) == manifest["sha256"] and len(extra) == manifest["rows"]
    annual = base.merge(extra, on=KEY, how="left", validate="one_to_one", indicator=True)
    match_rate = float(annual._merge.eq("both").mean())
    annual["year"] = annual.quarter.str[:4].astype(int)
    annual = annual.sort_values(["info_date", "if_adjusted", "rice_create_tm"],
                                ascending=[True, False, True])
    cap = pd.read_parquet(MARKET_CAP).rename(columns=lambda s: s.replace(".SZ", ".XSHE").replace(".SH", ".XSHG"))
    cap.index = cap.index.to_period("M")
    assert cap.index.is_unique and cap.columns.is_unique
    cap = cap.reindex(columns=data.symbols)
    market = pd.read_parquet(MARKET_INDEX)
    market = market.loc[market.order_book_id.eq("H00906.INDX")].set_index("date").close.reindex(data.cal)
    periods = data.cal.to_period("M")
    ends = np.flatnonzero(periods[:-1] != periods[1:])
    rows, audit, unusual_marks = [], [], []
    for start, end in zip(ends[:-1], ends[1:]):
        day = data.cal[start]
        if data.cal[end].year < 2010:
            continue
        # The previous fiscal year enters formations from the June close onward.
        year = day.year - (1 if day.month >= 6 else 2)
        current, previous = accounts_as_of(annual, year, day, data.symbols)
        preferred = current.equity_preferred_stock.fillna(0).to_numpy(float)
        book = current.equity_parent_company.to_numpy(float) - preferred
        last_december = cap.loc[pd.Period(f"{year}-12", freq="M")].to_numpy(float)
        bm = np.divide(book, last_december, out=np.full(data.N, np.nan),
                       where=(last_december > 0) & (book > 0))
        assets, previous_assets = current.total_assets.to_numpy(float), previous.total_assets.to_numpy(float)
        inv = np.divide(assets, previous_assets, out=np.full(data.N, np.nan),
                        where=(assets > 0) & (previous_assets > 0)) - 1
        denom = current.total_equity.to_numpy(float) - preferred
        expense = current[["cost_of_goods_sold", "selling_expense", "ga_expense", "financing_interest_expense"]]
        # Cost-of-sales reporting identifies comparable operating accounts. RQData's
        # generic interest expense is a different line, used principally by financial firms.
        comparable = expense.cost_of_goods_sold.notna() & expense[["selling_expense", "ga_expense"]].notna().any(axis=1)
        op = np.divide(current.operating_revenue.to_numpy(float) - expense.fillna(0).sum(axis=1).to_numpy(float),
                       denom, out=np.full(data.N, np.nan), where=(denom > 0) & comparable.to_numpy())
        formation_cap = cap.loc[periods[start]].to_numpy(float)
        eligible = (data.a("membership")[start] & data.a("listed")[start] & data.a("observed")[start]
                    & data.a("status_known")[start] & ~data.a("is_st")[start]
                    & np.isfinite(formation_cap) & (formation_cap > 0))
        size = np.where(eligible, (formation_cap > np.median(formation_cap[eligible])).astype(float), np.nan)
        returns, fallbacks = monthly_security_returns(data, start, end, eligible)
        unusual_marks.extend({"month_end": str(data.cal[end].date()), **row} for row in fallbacks)
        value, n_value = legs(size, bm, formation_cap, returns)
        profit, n_profit = legs(size, op, formation_cap, returns)
        investment, n_investment = legs(size, inv, formation_cap, returns)
        rf = np.prod(1 + data.rf[start+1:end+1]) - 1
        mkt = market.iloc[end] / market.iloc[start] - 1 - rf
        small_minus_big = [float(np.mean(x[0] - x[1])) for x in (value, profit, investment)]
        rows.append({"date": data.cal[end], "formation_date": day, "MKT": mkt, "RF": rf,
                     "SMB3": small_minus_big[0], "SMB5": np.mean(small_minus_big),
                     "HML": np.mean(value[:, 2] - value[:, 0]),
                     "RMW": np.mean(profit[:, 2] - profit[:, 0]),
                     "CMA": np.mean(investment[:, 0] - investment[:, 2])})
        audit.append({"date": data.cal[end], "formation_date": day, "fiscal_year": year,
                      "formation_eligible": int(eligible.sum()), "value_names": int(n_value.sum()),
                      "profitability_names": int(n_profit.sum()), "investment_names": int(n_investment.sum()),
                      "smallest_value_cell": int(n_value.min()), "smallest_profit_cell": int(n_profit.min()),
                      "smallest_investment_cell": int(n_investment.min()),
                      "profit_names_missing_interest_detail": int((eligible & np.isfinite(op) &
                                                                    expense.financing_interest_expense.isna()).sum()),
                      "max_account_info_date": current.info_date.max()})
    factors = pd.DataFrame(rows)
    assert factors.date.dt.to_period("M").tolist() == list(pd.period_range("2010-01", "2026-10", freq="M"))
    assert np.isfinite(factors.iloc[:, 2:]).all().all()
    coverage = pd.DataFrame(audit)
    assert (coverage.max_account_info_date < coverage.formation_date).all()
    factors.to_csv(OUT / "monthly_factors.csv", index=False)
    coverage.to_csv(OUT / "formation_coverage.csv", index=False)
    core.write_json(OUT / "construction.json", {
        "universe": "Historical CSI 800; formation-date listed, non-ST securities with genuine closes and positive cap.",
        "sort": "Monthly 2x3 sorts. Size median on formation universe; each characteristic uses its own 30/70 percentiles.",
        "weights": "Prior-month formation total-cap weights fixed for the following calendar month's stock return.",
        "account_rule": "Fiscal years enter at June close. Only information dates strictly before formation close.",
        "HML": "High minus low parent book equity less preferred equity (where reported) over prior December market cap.",
        "RMW": "Annual operating revenue less available cost of goods sold, selling, management and financing interest "
               "expenses, over consolidated equity less preferred equity (where reported). Comparable operating accounts "
               "require cost of sales and either selling or management detail. Missing expense lines contribute zero "
               "only for eligible reports; coverage of missing financing interest is recorded.",
        "CMA": "Low minus high fiscal-year asset growth, requiring two positive annual asset values.",
        "market": "CSI 800 total return less compounded project cash proxy.",
        "SMB3": "Size spread from value sorts.",
        "SMB5": "Average of the size spreads from value, profitability and investment sorts.",
        "financial_version_join_match": match_rate, "months": len(factors), "last_factor_date": factors.date.iloc[-1],
        "exception_marks": unusual_marks,
        "sources": {p.relative_to(ROOT).as_posix(): core.sha256(p)
                    for p in [BASE_ACCOUNTS, SUPPLEMENT, MARKET_CAP, MARKET_INDEX, CASH]},
    })
    print(f"{len(factors)} monthly observations. Annual version-key match: {match_rate:.2%}. "
          f"Exceptional terminal marks: {len(unusual_marks)}.", flush=True)


if __name__ == "__main__":
    core.OUT = OUT
    build(core.Inputs())
