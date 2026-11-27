"""Ledger-exact retrospective attribution of deep versus linear return signals."""
import sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from preprocessing.core import array,metadata,FEATURES,write_json,write_frame,sha256

OUT=ROOT/'output/return_economic_attribution_20261110'
BASE=ROOT/'output/linear_signal_comparison_20261110'
MODELS=['STOCK_JEPA','LinearHistory','LinearHistoryRank']
NAMES={'STOCK_JEPA':'STOCK-JEPA','LinearHistory':'History linear (MSE)','LinearHistoryRank':'History linear (RankIC)'}
SECTORS={'UNKNOWN':'Unknown','10':'Oil and petrochemicals','11':'Coal','12':'Nonferrous metals','20':'Power and utilities','21':'Steel',
 '22':'Chemicals','23':'Construction','24':'Building materials','25':'Light manufacturing','26':'Machinery','27':'Electrical equipment and new energy',
 '28':'Defense','30':'Automobiles','31':'Retail','32':'Consumer services','33':'Home appliances','34':'Textiles and apparel','35':'Pharmaceuticals',
 '36':'Food and beverages','37':'Agriculture','40':'Banks','41':'Non-bank financials','42':'Real estate','43':'Diversified financials',
 '50':'Transportation','60':'Electronics','61':'Telecommunications','62':'Computers','63':'Media','70':'Conglomerates'}
SOURCES={}
def source(p):
    p=Path(p);SOURCES[str(p.relative_to(ROOT))]=sha256(p);return p
def read(p):return json.loads(source(p).read_text('utf-8'))
def frame(p):return pd.read_parquet(source(p))
def log(s):print(s,flush=True)

def load_ledgers(calendar,symbols):
    ids={s:i for i,s in enumerate(symbols)};result={};checks=[]
    for model in MODELS:
        path=BASE/f'portfolios/{model}/backtests/test/GARCH_X_lambda2';nav=frame(path/'nav.parquet');hold=frame(path/'holdings.parquet');trade=frame(path/'trades.parquet');events=read(path/'corporate_events.json')
        dates=pd.DatetimeIndex(nav.date);T=len(nav);N=len(symbols);V=np.zeros((T,N));flow=np.zeros_like(V);transfer=np.zeros_like(V)
        ti=dates.get_indexer(hold.date);si=hold.symbol.map(ids).to_numpy();V[ti,si]=hold.value.to_numpy()
        ti=dates.get_indexer(trade.execution_date);si=trade.symbol.map(ids).to_numpy();signed=np.where(trade.side.eq('buy'),1,-1)*trade.notional.to_numpy()
        np.add.at(flow,(ti,si),signed)
        for event in events:
            if event['event']=='entitlement_delivered':
                t=dates.get_loc(pd.Timestamp(event['date']));v=event['market_value'];transfer[t,ids[event['old']]]-=v;transfer[t,ids[event['new']]]+=v
        previous=np.vstack([np.zeros((1,N)),V[:-1]]);pnl=V-previous-flow-transfer
        prevnav=np.r_[1.,nav.nav.to_numpy()[:-1]];prevcash=np.r_[1.,(nav.nav*nav.cash_weight).to_numpy()[:-1]]
        cash=prevcash*nav.rf_return.to_numpy();fees=trade.groupby('execution_date').fee.sum().reindex(dates,fill_value=0).to_numpy()
        # The saved sparse holdings table omits positions valued <=1e-8.
        # Recover their aggregate balance independently from NAV and cash; keep
        # its change as an explicit tiny-position contribution, not a sector gain.
        unreported=nav.nav.to_numpy()*(1-nav.cash_weight.to_numpy())-V.sum(1)
        assert unreported.min()>-1e-10 and unreported.max()<N*1e-8+1e-10
        rounding=unreported-np.r_[0.,unreported[:-1]]
        reconstructed=pnl.sum(1)+cash-fees+rounding;actual=nav.nav.to_numpy()-prevnav;error=reconstructed-actual
        assert np.max(abs(error))<1e-10,(model,float(np.max(abs(error))))
        assert np.allclose(fees/prevnav,nav.cost_fraction,atol=1e-10)
        W=np.divide(previous,prevnav[:,None]);result[model]={'nav':nav,'dates':dates,'V':V,'pnl':pnl,'cash':cash,'fees':fees,'rounding':rounding,'prevnav':prevnav,'W':W,
            'trade':trade,'decisions':frame(path/'decisions.parquet')}
        checks.append({'model':model,'maximum_daily_NAV_change_reconciliation_error':float(np.max(abs(error))),'maximum_value_omitted_by_sparse_holdings_threshold':float(unreported.max()),'conversion_transfer_sum_max':float(abs(transfer.sum(1)).max()),'passed':True})
        log('Ledger reconciled: '+model)
    dates=result[MODELS[0]]['dates'];assert all(d['dates'].equals(dates) for d in result.values())
    write_json(OUT/'ledger_reconciliation.json',checks)
    return result,dates,calendar.get_indexer(dates)

def market_styles(calendar,symbols,dates,pos,ledgers):
    features=array('features40');company=array('company_features6');member=array('membership');listed=array('listed');observed=array('observed');returns=array('log_return_one_day')
    market=frame(ROOT/'data/processed_v1/market_context.parquet').set_index('trade_date')
    market_all=np.asarray(features[:,0,FEATURES.index('market_volatility_21')],float)
    threshold=float(np.nanquantile(market_all[(calendar.year>=2018)&(calendar.year<=2019)],.75))
    records=[];exposures=[]
    for k,(date,t) in enumerate(zip(dates,pos)):
        s=t-1;pool=member[s]&listed[s]&observed[s];r=np.expm1(np.asarray(returns[t],float));row={'date':date,
            'market_return':float(np.expm1(market.loc[date,'market_log_return'])),
            'known_market_vol_ann':float(features[s,0,FEATURES.index('market_volatility_21')]*np.sqrt(252)),
            'known_market_momentum63':float(np.expm1(features[s,0,FEATURES.index('market_momentum_63')])),
            'known_breadth':float(features[s,0,FEATURES.index('up_breadth')]),
            'known_pair_correlation':float(features[s,0,FEATURES.index('average_pair_correlation_63')]),
            'known_high_vol':bool(features[s,0,FEATURES.index('market_volatility_21')]>threshold)}
        variables={'size':np.asarray(company[s,:,0],float),'momentum':np.asarray(features[s,:,FEATURES.index('momentum_63')],float),
            'volatility':np.asarray(features[s,:,FEATURES.index('volatility_21')],float),
            'liquidity_cost':np.asarray(features[s,:,FEATURES.index('amihud_21')],float),
            'relative_amount':np.asarray(features[s,:,FEATURES.index('relative_amount_21')],float)}
        ranks={}
        for name,v in variables.items():
            available=pool&np.isfinite(v);idx=np.flatnonzero(available);order=idx[np.argsort(v[idx],kind='stable')];n=max(1,int(len(order)*.2))
            ranks[name]=np.full(len(symbols),np.nan);ranks[name][idx]=rankdata(v[idx])/max(len(idx),1)
            if name in ['size','momentum','volatility']:
                low,high=order[:n],order[-n:]
                for label,group in [('low',low),('high',high)]:
                    valid=np.isfinite(r[group]);row[name+'_'+label+'_return']=float(np.mean(r[group][valid])) if valid.any() else np.nan
                    row[name+'_'+label+'_coverage']=float(valid.mean())
        for model,d in ledgers.items():
            weights=d['W'][k];rec={'date':date,'model':model,'equity_weight':float(weights.sum())}
            for name,v in ranks.items():
                good=np.isfinite(v)&(weights>0);mass=float(weights[good].sum())
                rec[name+'_percentile']=float(weights[good]@v[good]/mass) if mass>1e-12 else np.nan
                rec[name+'_coverage_weight']=mass
            exposures.append(rec)
        records.append(row)
    m=pd.DataFrame(records);e=pd.DataFrame(exposures);write_frame(OUT/'market_style_daily.parquet',m);e.to_csv(OUT/'holdings_style_daily.csv',index=False)
    write_json(OUT/'market_state_definition.json',{'previous_close_inputs':True,'high_vol_daily_threshold':threshold,'threshold_fitted_to':'unique 2018-2019 dates','style_groups':'lagged known characteristics; observable next-day returns; gross descriptive diagnostics'})
    return m,e

def quarter_tables(ledgers,dates,market,exposure):
    rows=[]
    for quarter in sorted(dates.to_period('Q').unique()):
        mask=dates.to_period('Q')==quarter;indices=np.flatnonzero(mask);q=market.loc[mask];row={'quarter':str(quarter),'start':str(dates[indices[0]].date()),'end':str(dates[indices[-1]].date()),
            'observations':len(q),'role':'primary' if quarter.year<2026 else 'confirmation',
            'market_return':float(np.prod(1+q.market_return)-1),'known_market_vol_ann':float(q.known_market_vol_ann.mean()),
            'high_vol_fraction':float(q.known_high_vol.mean()),'negative_trend_fraction':float(q.known_market_momentum63.lt(0).mean()),
            'known_market_momentum63':float(q.known_market_momentum63.mean()),'breadth':float(q.known_breadth.mean()),'pair_correlation':float(q.known_pair_correlation.mean())}
        for style,sign in [('size',-1),('momentum',1),('volatility',-1)]:
            low=float(np.prod(1+q[style+'_low_return'].dropna())-1);high=float(np.prod(1+q[style+'_high_return'].dropna())-1)
            row[style+'_return_gap']=sign*(high-low);row[style+'_min_daily_leg_coverage']=float(q[[style+'_low_coverage',style+'_high_coverage']].min().min())
        for model,d in ledgers.items():
            nav=d['nav'];row[model+'_return']=float(np.prod(1+nav.net_return.loc[mask])-1);row[model+'_turnover']=float(nav.turnover_fraction.loc[mask].sum());row[model+'_fee_sum']=float(nav.cost_fraction.loc[mask].sum())
            row[model+'_max_stale_weight']=float(nav.stale_weight.loc[mask].max());row[model+'_max_external_unquoted_value']=float(nav.external_unquoted_rights_value.loc[mask].max())
            ex=exposure[exposure.model.eq(model)&exposure.date.isin(dates[mask])]
            for name in ['size','momentum','volatility','liquidity_cost','relative_amount']:row[model+'_'+name+'_percentile']=float(ex[name+'_percentile'].mean())
        for control in MODELS[1:]:row['active_'+control]=row['STOCK_JEPA_return']-row[control+'_return']
        rows.append(row)
    q=pd.DataFrame(rows);q.to_csv(OUT/'all_calendar_quarters.csv',index=False)
    primary=q[q.role.eq('primary')].copy();primary['minimum_advantage']=primary[['active_LinearHistory','active_LinearHistoryRank']].min(axis=1);primary['maximum_advantage']=primary[['active_LinearHistory','active_LinearHistoryRank']].max(axis=1)
    both=primary[primary.minimum_advantage.gt(0)]
    choices=[('largest_common_advantage',both.sort_values('minimum_advantage',ascending=False).iloc[0]),
        ('highest_deep_return_when_beating_both',both.sort_values('STOCK_JEPA_return',ascending=False).iloc[0]),
        ('counterexample_worst_common_advantage',primary.sort_values('maximum_advantage').iloc[0])]
    selected=[{'selection_rule':name,**r.to_dict()} for name,r in choices];write_json(OUT/'selected_cases.json',selected)
    return q,selected

def case_attribution(case,ledgers,dates,pos,symbols):
    quarter=case['quarter'];mask=dates.to_period('Q')==pd.Period(quarter);ii=np.flatnonzero(mask);industry=array('industry_id');codes=read(ROOT/'data/processed_v1/company/metadata.json')['industry_codes']
    symbol_names=frame(ROOT/'data/rqdata_extension/baseline/security_master.parquet').set_index('symbol').display_name.to_dict()
    casefolder=OUT/'cases'/quarter;casefolder.mkdir(parents=True,exist_ok=True);stock_records=[];sector_records=[];checks=[]
    contributions={};other={}
    for model,d in ledgers.items():
        opening=float(d['prevnav'][ii[0]]);contributions[model]=d['pnl'][mask]/opening
        other[model]={'cash':float(d['cash'][mask].sum()/opening),'fees':float(-d['fees'][mask].sum()/opening),'rounding':float(d['rounding'][mask].sum()/opening)}
    for control in MODELS[1:]:
        active=contributions['STOCK_JEPA']-contributions[control];stock=active.sum(0);mean_w=(ledgers['STOCK_JEPA']['W'][mask]-ledgers[control]['W'][mask]).mean(0)
        sectors=np.zeros(len(codes))
        for a,k in enumerate(ii):sectors+=np.bincount(industry[pos[k]-1],weights=active[a],minlength=len(codes))
        for i,value in enumerate(stock):
            if abs(value)<1e-10 and abs(mean_w[i])<1e-8:continue
            stock_records.append({'quarter':quarter,'control':control,'symbol':symbols[i],'display_name_current_only':symbol_names.get(symbols[i],''),
                'active_return_contribution':float(value),'mean_active_weight':float(mean_w[i]),
                'deep_mean_weight':float(ledgers['STOCK_JEPA']['W'][mask,i].mean()),'linear_mean_weight':float(ledgers[control]['W'][mask,i].mean())})
        for i,value in enumerate(sectors):sector_records.append({'quarter':quarter,'control':control,'industry_code':codes[i],'industry':SECTORS[codes[i]],'active_return_contribution':float(value)})
        cash=other['STOCK_JEPA']['cash']-other[control]['cash'];fees=other['STOCK_JEPA']['fees']-other[control]['fees'];rounding=other['STOCK_JEPA']['rounding']-other[control]['rounding']
        for name,value in [('Cash interest',cash),('Fees',fees),('Unreported tiny positions',rounding)]:sector_records.append({'quarter':quarter,'control':control,'industry_code':name,'industry':name,'active_return_contribution':value})
        actual=case['active_'+control];total=float(stock.sum()+cash+fees+rounding)
        assert abs(total-actual)<2e-6,(quarter,control,total,actual)
        checks.append({'quarter':quarter,'control':control,'quarterly_active_return':actual,'stock_PnL_contribution':float(stock.sum()),'cash_contribution':cash,'fee_contribution':fees,'tiny_position_contribution':rounding,'reconciliation_error':total-actual})
    stocks=pd.DataFrame(stock_records);sectors=pd.DataFrame(sector_records);stocks.to_csv(casefolder/'stock_attribution.csv',index=False);sectors.to_csv(casefolder/'industry_attribution.csv',index=False);write_json(casefolder/'reconciliation.json',checks)
    return stocks,sectors

def decision_trace(case,stocks,ledgers,calendar,symbols):
    quarter=case['quarter'];folder=OUT/'cases'/quarter;ids={s:i for i,s in enumerate(symbols)};features=array('features40');member=array('membership');listed=array('listed');known=array('status_known');buy=array('can_buy')
    start,end=pd.Timestamp(case['start']),pd.Timestamp(case['end']);records=[];decisions=ledgers['STOCK_JEPA']['decisions'];scheduled=decisions[decisions.reason.eq('scheduled')&decisions.decision_date.between(start,end)]
    # First common scheduled decision in the selected calendar quarter: the date
    # itself is chosen without searching the subsequent trade outcome.
    decision=pd.Timestamp(scheduled.decision_date.iloc[0]);year=decision.year;t=calendar.get_loc(decision)
    signals={}
    for model in MODELS:
        root=ROOT/'output/return_v1' if model=='STOCK_JEPA' else ROOT/'output/return_linear_history_v1_20261110';tag='signals_rank' if model=='LinearHistoryRank' else 'signals'
        f=frame(root/f'{tag}/signals_{year}.parquet');f=f[f.decision_date.eq(decision)].copy();index=f.symbol.map(ids).to_numpy();mu=np.full(len(symbols),np.nan);mu[index]=f.predicted_return_21_simple
        eligible=member[t]&listed[t]&known[t]&buy[t]&np.isfinite(mu);percentile=np.full(len(symbols),np.nan);percentile[eligible]=rankdata(mu[eligible])/eligible.sum();signals[model]=(mu,percentile)
    selected=set()
    for control in MODELS[1:]:
        s=stocks[stocks.control.eq(control)];selected.update(s.nlargest(5,'active_return_contribution').symbol);selected.update(s.nsmallest(3,'active_return_contribution').symbol)
    execution=calendar[t+1]
    for symbol in sorted(selected):
        i=ids[symbol];rec={'quarter':quarter,'decision_date':decision,'execution_date':execution,'symbol':symbol,
            'momentum63_at_decision':float(np.expm1(features[t,i,FEATURES.index('momentum_63')])),'volatility21_ann_at_decision':float(features[t,i,FEATURES.index('volatility_21')]*np.sqrt(252)),
            'relative_amount_at_decision':float(features[t,i,FEATURES.index('relative_amount_21')]),'drawdown63_at_decision':float(features[t,i,FEATURES.index('drawdown_63')])}
        for model,d in ledgers.items():
            rec[model+'_raw_forecast']=float(signals[model][0][i]);rec[model+'_forecast_percentile']=float(signals[model][1][i])
            k=d['dates'].get_loc(execution);rec[model+'_post_execution_weight']=float(d['V'][k,i]/d['nav'].nav.iloc[k])
            trades=d['trade'];z=trades[trades.execution_date.eq(execution)&trades.symbol.eq(symbol)]
            rec[model+'_signed_trade_notional']=float((np.where(z.side.eq('buy'),1,-1)*z.notional).sum())
        records.append(rec)
    pd.DataFrame(records).to_csv(folder/'first_scheduled_decision_trace.csv',index=False)
    for model,d in ledgers.items():
        dec=d['decisions'];dec[dec.decision_date.between(start,end)].to_csv(folder/(model+'_decisions.csv'),index=False)
        trade=d['trade'];trade[trade.execution_date.between(start,end)].to_csv(folder/(model+'_trades.csv'),index=False)

def main():
    OUT.mkdir(exist_ok=True);config=read(ROOT/'config/economic_attribution_20261110.json');calendar,symbols=metadata()
    ledgers,dates,pos=load_ledgers(calendar,symbols);market,exposure=market_styles(calendar,symbols,dates,pos,ledgers);quarters,cases=quarter_tables(ledgers,dates,market,exposure)
    for case in cases:
        stocks,sectors=case_attribution(case,ledgers,dates,pos,symbols);decision_trace(case,stocks,ledgers,calendar,symbols)
    for rel,digest in SOURCES.items():assert sha256(ROOT/rel)==digest,rel
    write_json(OUT/'completion.json',{'numerical_stage_complete':True,'cases':[r['quarter'] for r in cases],'sources_sha256':SOURCES,'original_files_unchanged':True,'new_models_or_trades':False,'retrospective_cases_not_predictive_regime_rules':True})
    print(quarters[['quarter','market_return','size_return_gap','momentum_return_gap','volatility_return_gap','STOCK_JEPA_return','active_LinearHistory','active_LinearHistoryRank']].to_string(index=False),flush=True)
    print('SELECTED',[(r['quarter'],r['selection_rule']) for r in cases],flush=True)

if __name__=='__main__':main()
