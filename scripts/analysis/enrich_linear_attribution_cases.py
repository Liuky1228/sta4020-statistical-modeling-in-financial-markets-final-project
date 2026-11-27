"""Add actual entry/exit episodes and decision-day versus nondecision signal traces."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/analysis')]
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import attribute_linear_comparison as a
from preprocessing.core import array,metadata,write_json

calendar,symbols=metadata();ids={s:i for i,s in enumerate(symbols)};ledgers,dates,pos=a.load_ledgers(calendar,symbols)
cases=a.read(a.OUT/'selected_cases.json');features=array('features40');membership=array('membership');listed=array('listed');known=array('status_known');canbuy=array('can_buy');prices=array('adjusted_close');cache={}
def signal_vector(model,date):
    key=(model,date.year)
    if key not in cache:
        root=ROOT/'output/return_v1' if model=='STOCK_JEPA' else ROOT/'output/return_linear_history_v1_20261110';tag='signals_rank' if model=='LinearHistoryRank' else 'signals'
        cache[key]=a.frame(root/f'{tag}/signals_{date.year}.parquet').set_index('decision_date')
    f=cache[key].loc[[date]];mu=np.full(len(symbols),np.nan);idx=f.symbol.map(ids).to_numpy();mu[idx]=f.predicted_return_21_simple
    t=calendar.get_loc(date);eligible=membership[t]&listed[t]&known[t]&canbuy[t]&np.isfinite(mu);r=np.full(len(symbols),np.nan);r[eligible]=rankdata(mu[eligible])/max(1,eligible.sum())
    return mu,r

for case in cases:
    folder=a.OUT/'cases'/case['quarter'];stocks=pd.read_csv(folder/'stock_attribution.csv');chosen=set()
    for control in a.MODELS[1:]:
        sub=stocks[stocks.control.eq(control)];chosen.update(sub.nlargest(5,'active_return_contribution').symbol);chosen.update(sub.nsmallest(3,'active_return_contribution').symbol)
    mask=dates.to_period('Q')==pd.Period(case['quarter']);ii=np.flatnonzero(mask);episodes=[];snapshots=set()
    for symbol in sorted(chosen):
        i=ids[symbol];snapshots.add((pd.Timestamp(case['start']),symbol,'quarter_first_close'))
        scheduled=ledgers['STOCK_JEPA']['decisions'];scheduled=scheduled[scheduled.reason.eq('scheduled')&scheduled.decision_date.between(case['start'],case['end'])]
        snapshots.add((pd.Timestamp(scheduled.decision_date.iloc[0]),symbol,'first_scheduled_decision'))
        for model,d in ledgers.items():
            material=d['V'][:,i]/d['nav'].nav.to_numpy()>1e-4;before=np.r_[False,material[:-1]];starts=np.flatnonzero(material&~before);ends=np.flatnonzero(~material&before)
            for start in starts:
                candidates=ends[ends>start];end=int(candidates[0]) if len(candidates) else len(dates)-1
                lo=max(start,int(ii[0]));hi=min(end,int(ii[-1]))
                if lo>hi:continue
                trades=d['trade'];entry=trades[trades.symbol.eq(symbol)&trades.execution_date.eq(dates[start])&trades.side.eq('buy')]
                decision=pd.Timestamp(entry.decision_date.min()) if len(entry) else pd.NaT
                if pd.notna(decision):snapshots.add((decision,symbol,'material_position_entry_'+model))
                inwindow=trades[trades.symbol.eq(symbol)&trades.execution_date.between(dates[lo],dates[hi])]
                opening=float(d['prevnav'][ii[0]])
                entrypos=calendar.get_loc(dates[start]);exitpos=calendar.get_loc(dates[end]);price_return=float(prices[exitpos,i]/prices[entrypos,i]-1) if np.isfinite(prices[exitpos,i]) and np.isfinite(prices[entrypos,i]) else np.nan
                episodes.append({'quarter':case['quarter'],'model':model,'symbol':symbol,'material_threshold_weight':.0001,
                    'entry_date':dates[start],'entry_decision_date':decision,'exit_date':dates[end],
                    'exit_is_observed':bool(not material[end]),'entry_to_exit_adjusted_price_return':price_return,'attribution_start':dates[lo],'attribution_end':dates[hi],
                    'quarter_stock_PnL_contribution':float(d['pnl'][lo:hi+1,i].sum()/opening),'quarter_stock_fee_contribution':float(-inwindow.fee.sum()/opening),
                    'maximum_actual_weight':float((d['V'][lo:hi+1,i]/d['nav'].nav.to_numpy()[lo:hi+1]).max())})
    pd.DataFrame(episodes).to_csv(folder/'material_holding_episodes.csv',index=False)
    records=[]
    for date,symbol,reason in sorted(snapshots):
        t=calendar.get_loc(date);i=ids[symbol]
        if date not in dates:continue
        k=dates.get_loc(date);nextk=min(k+1,len(dates)-1)
        row={'signal_date':date,'symbol':symbol,'snapshot_reason':reason,'known_momentum63':float(np.expm1(features[t,i,a.FEATURES.index('momentum_63')])),
             'known_relative_amount21':float(features[t,i,a.FEATURES.index('relative_amount_21')]),'known_volatility21_ann':float(features[t,i,a.FEATURES.index('volatility_21')]*np.sqrt(252))}
        for model,d in ledgers.items():
            mu,rank=signal_vector(model,date);row[model+'_forecast']=float(mu[i]);row[model+'_forecast_percentile']=float(rank[i]);row[model+'_close_weight']=float(d['V'][k,i]/d['nav'].nav.iloc[k])
            row[model+'_next_close_weight']=float(d['V'][nextk,i]/d['nav'].nav.iloc[nextk]);row[model+'_actual_decision']=bool(d['decisions'].decision_date.eq(date).any())
        records.append(row)
    pd.DataFrame(records).to_csv(folder/'signal_and_holding_timeline.csv',index=False)
    firstexec=pd.Timestamp(scheduled.execution_date.iloc[0]);split=[]
    for name,part in [('before_first_scheduled_execution',mask&(dates<firstexec)),('from_first_scheduled_execution',mask&(dates>=firstexec))]:
        for model,d in ledgers.items():
            split.append({'quarter':case['quarter'],'segment':name,'model':model,'first_execution':firstexec,'net_return':float(np.prod(1+d['nav'].net_return.loc[part])-1)})
    pd.DataFrame(split).to_csv(folder/'execution_timing_subperiods.csv',index=False)
    print('Enriched',case['quarter'],'episodes',len(episodes),'signal snapshots',len(records),flush=True)
f=a.frame(ROOT/'output/return_v1/predictions/predictions_2024.parquet')
f=f[f.decision_date.eq('2024-01-02')&f.symbol.isin(['002821.XSHE','300759.XSHE','688385.XSHG'])]
f[['symbol','decision_date','execution_date','target_end_date','predicted_return_21_simple','return_21_simple']].to_csv(a.OUT/'cases/2024Q1/legacy_holdings_new_model_labels.csv',index=False)
for p,digest in a.SOURCES.items():assert a.sha256(ROOT/p)==digest
write_json(a.OUT/'trade_trace_completion.json',{'passed':True,'original_sources_unchanged':True,'sources_sha256':a.SOURCES,
    'all_dates_are_recorded_events':'Quarter case windows are retrospective; signal snapshots at nondecision dates are explicitly marked and do not imply execution.'})
