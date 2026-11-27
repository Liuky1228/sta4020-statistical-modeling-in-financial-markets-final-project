"""Compare net strategy NAV and risk of each strategy's own simulated holdings."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
from .core import *
from risk_model.evaluate import coverage_tests,fz0,joint_tail_moment_test,hac_difference

def summaries():
    lock=read(OUT/'locked_selection.json');aversion=lock['common_risk_aversion'];rows=[];navs={};risks={}
    variants=['Equal_weight','Alpha_only']+cfg()['risk_models']
    for variant in variants:
        folder=OUT/f'backtests/test/{variant}_lambda{aversion:g}';result=read(folder/'complete.json')
        navs[variant]=pd.read_parquet(folder/'nav.parquet');risks[variant]=pd.read_parquet(folder/'daily_actual_holdings_risk.parquet')
        for period,metric in result['metrics'].items():rows.append({'model':variant,'period':period,**metric,
          'decisions_full_period':result['decisions'],'dynamic_decisions_full_period':result['dynamic_decisions'],'trades_full_period':result['trades']})
    frame=pd.DataFrame(rows);write_frame(OUT/'evaluation/performance.parquet',frame);write_json(OUT/'evaluation/performance.json',rows)
    riskrows=[]
    for variant,f in risks.items():
        for period,years in [('primary_OOS',list(range(2020,2026))),('confirmation',[2026]),('full_OOS',list(range(2020,2027)))]:
            selected=f[f.decision_date.dt.year.isin(years)];valid=selected[selected.outcome_complete.eq(True)&selected.equity_weight.gt(1e-8)].copy()
            for marks in ('all_marks','fresh_marks'):
                use=valid if marks=='all_marks' else valid[valid.fresh_marks.eq(True)]
                indices=metadata()[0].get_indexer(use.decision_date)
                for q in (.95,.99):
                    x=use.actual_market_loss.to_numpy(float);v=use[f'raw_VaR{int(100*q)}'].to_numpy();e=use[f'raw_ES{int(100*q)}'].to_numpy()
                    s=fz0(x,v,e,q)
                    riskrows.append({'model':variant,'period':period,'marks':marks,'VaR_level':q,'forecast_object':'actual post-execution holdings at decision close',
                      'loss_object':'next-close market loss before next-close execution costs','mean_forecast_annual_sigma':float(use.forecast_sigma1.mean()*np.sqrt(252)),
                      'forecasts':len(selected),'immature':int(selected.outcome_complete.eq(False).sum()),
                      'FZ0_mean':float(np.nanmean(s)) if len(s) else None,**coverage_tests(x>v,indices,q),**joint_tail_moment_test(x,v,e,indices,q)})
    write_json(OUT/'evaluation/actual_holdings_VaR_ES.json',riskrows)
    write_frame(OUT/'evaluation/actual_holdings_VaR_ES.parquet',pd.DataFrame([{k:v for k,v in r.items() if k!='transitions'} for r in riskrows]))
    return frame,navs

def statistical_comparison(navs):
    cal,_=metadata();rows=[];bootstrap=[];rng=np.random.default_rng(cfg()['seed'])
    baseline=navs['GARCH'][['date','net_return','rf_return']].rename(columns={'net_return':'GARCH_return'})
    for period,years in [('primary_OOS',list(range(2020,2026))),('confirmation',[2026])]:
        common=baseline[baseline.date.dt.year.isin(years)].copy()
        for name,f in navs.items():
            if name=='GARCH':continue
            common=common.merge(f[['date','net_return']].rename(columns={'net_return':name}),on='date',how='inner')
        common=common[common.date.gt(pd.Timestamp('2020-01-02'))];n=len(common)
        for name in navs:
            if name=='GARCH':continue
            delta=common[name]-common.GARCH_return;h=hac_difference(delta,21)
            rows.append({'period':period,'model':name,'baseline':'GARCH','mean_daily_return_difference':h['mean_GARCH_X_minus_GARCH'],
              'HAC_standard_error':h['HAC_standard_error'],'HAC_pvalue':h['two_sided_normal_pvalue'],'days':len(delta)})
        # Paired circular 63-session blocks preserve common market outcomes and serial clustering.
        cols=['GARCH_return']+[name for name in navs if name!='GARCH'];returns=common[cols].to_numpy();rf=common.rf_return.to_numpy();diffs=[]
        for j in range(2000):
            starts=rng.integers(0,n,int(np.ceil(n/63)));ix=((starts[:,None]+np.arange(63))%n).ravel()[:n]
            ex=returns[ix]-rf[ix,None];sh=ex.mean(0)/np.maximum(ex.std(0,ddof=1),1e-12)*np.sqrt(252);diffs.append(sh[1:]-sh[0])
        diff=np.asarray(diffs)
        for j,name in enumerate(cols[1:]):bootstrap.append({'period':period,'model':name,'baseline':'GARCH',
          'Sharpe_difference_CI_low':float(np.quantile(diff[:,j],.025)),'Sharpe_difference_CI_high':float(np.quantile(diff[:,j],.975)),
          'block_sessions':63,'replications':2000,'multiple_model_search_adjusted':False})
    write_json(OUT/'evaluation/paired_return_tests.json',rows);write_json(OUT/'evaluation/paired_Sharpe_bootstrap.json',bootstrap)
    return rows,bootstrap

def risk_forecast_scores():
    base=pd.read_parquet(ROOT/'output/risk_v1/evaluation/GARCH_daily_QLIKE.parquet')[['date','QLIKE']];rows=[]
    for model in ('GARCH_X','GJR','GJR_X'):
        path=ROOT/'output/risk_v1/evaluation/X_0p01_daily_QLIKE.parquet' if model=='GARCH_X' else OUT/f'gjr/{model}_daily_QLIKE.parquet'
        f=pd.read_parquet(path)[['date','QLIKE']].merge(base,on='date',suffixes=('_model','_base'))
        for period,years in [('validation',[2018,2019]),('primary_OOS',list(range(2020,2026))),('confirmation',[2026])]:
            use=f[f.date.dt.year.isin(years)];h=hac_difference(use.QLIKE_model-use.QLIKE_base,21)
            rows.append({'model':model,'period':period,'QLIKE_model':float(use.QLIKE_model.mean()),'QLIKE_GARCH':float(use.QLIKE_base.mean()),
              'difference':h['mean_GARCH_X_minus_GARCH'],'HAC_pvalue':h['two_sided_normal_pvalue'],'days':len(use)})
    write_json(OUT/'evaluation/individual_variance_QLIKE.json',rows);return rows

def stress_held_portfolios():
    cal,symbols=metadata();ids={s:i for i,s in enumerate(symbols)};aversion=read(OUT/'locked_selection.json')['common_risk_aversion'];rows=[]
    industry=array('industry_id')
    for variant in ['Equal_weight','Alpha_only']+cfg()['risk_models']:
        holdings=pd.read_parquet(OUT/f'backtests/test/{variant}_lambda{aversion:g}/holdings.parquet')
        dates=holdings.date.unique()
        for date in dates:
            t=int(cal.get_indexer([date])[0]);folder=ROOT/f'output/risk_v1/snapshots/{cal[t].date()}'
            if not (folder/'stress_stock_returns.npz').exists():continue
            sub=holdings[holdings.date.eq(date)];si=sub.symbol.map(ids).to_numpy();w=sub.weight.to_numpy()
            with np.load(folder/'stress_stock_returns.npz') as a:idx=a['idx'];R=a['returns'];labels=a['stress_ids']
            lookup={int(i):j for j,i in enumerate(idx)};loss=np.zeros(len(labels));proxy_weight=0.
            for i,weight in zip(si,w):
                if int(i) in lookup:r=R[:,lookup[int(i)]]
                else:
                    same=industry[t,idx]==industry[t,i];r=np.median(R[:,same],axis=1) if same.any() else np.median(R,axis=1);proxy_weight+=weight
                loss-=weight*r
            for label,value in zip(labels,loss):rows.append({'date':pd.Timestamp(date),'model':variant,'stress_id':str(label),
              'loss':float(value),'industry_proxy_weight':proxy_weight,'object':'actual simulated holdings at decision close','common_stress_library':True})
    write_frame(OUT/'evaluation/actual_holdings_stress.parquet',pd.DataFrame(rows))

def valuation_sensitivity():
    from .backtest import performance
    aversion=read(OUT/'locked_selection.json')['common_risk_aversion'];rows=[]
    for variant in ['Equal_weight','Alpha_only']+cfg()['risk_models']:
        f=pd.read_parquet(OUT/f'backtests/test/{variant}_lambda{aversion:g}/nav.parquet').copy()
        original=f.nav.to_numpy();original_previous=np.r_[1,original[:-1]]
        x=f.NAV_external_rights_zero_sensitivity.to_numpy();previous=np.r_[1,x[:-1]]
        f['cash_weight']=f.cash_weight.to_numpy()*original/x
        f['stale_weight']=np.maximum(0,f.stale_weight.to_numpy()*original-f.external_unquoted_rights_value.to_numpy())/x
        f['pending_weight']=np.maximum(0,f.pending_weight.to_numpy()*original-f.external_unquoted_rights_value.to_numpy())/x
        f['turnover_fraction']=f.turnover_fraction.to_numpy()*original_previous/previous
        f['cost_fraction']=f.cost_fraction.to_numpy()*original_previous/previous
        f['net_return']=x/previous-1;f['nav']=x
        for period,years in [('primary_OOS',list(range(2020,2026))),('confirmation',[2026]),('full_OOS',list(range(2020,2027)))]:
            sub=f[f.date.dt.year.isin(years)]
            if sub.index[0]==0:sub=sub.iloc[1:]
            rows.append({'model':variant,'period':period,'assumption':'same executed trades; unquoted external rights marked at zero, no cash payout',
              'maximum_external_rights_value':float(f.external_unquoted_rights_value.max()),**performance(sub)})
    write_json(OUT/'evaluation/unquoted_rights_zero_valuation_sensitivity.json',rows)

def allocation_diagnostics():
    cal,symbols=metadata();ids={s:i for i,s in enumerate(symbols)};aversion=read(OUT/'locked_selection.json')['common_risk_aversion'];rows=[];garch_hold=None
    models=['GARCH','GARCH_X','GJR','GJR_X','Equal_weight','Alpha_only'];features=array('company_features6')
    names=['log_mcap','debt_to_assets','roe_ttm','ocf_to_avg_assets_ttm','asset_growth_yoy','quarterly_roa_std8']
    for model in models:
        folder=OUT/f'backtests/test/{model}_lambda{aversion:g}';h=pd.read_parquet(folder/'holdings.parquet');nav=pd.read_parquet(folder/'nav.parquet');dec=pd.read_parquet(folder/'decisions.parquet')
        h=h[h.date.dt.year.between(2020,2025)].copy();nav=nav[nav.date.dt.year.between(2020,2025)]
        if model=='GARCH':
            garch_hold=h[['date','symbol','weight']].rename(columns={'weight':'weight_GARCH'})
            garch_cash=nav.set_index('date').cash_weight
        compare=h[['date','symbol','weight']].merge(garch_hold,on=['date','symbol'],how='outer').fillna({'weight':0,'weight_GARCH':0})
        daily_active=.5*compare.assign(delta=np.abs(compare.weight-compare.weight_GARCH)).groupby('date').delta.sum()
        daily_active+=.5*np.abs(nav.set_index('date').cash_weight.reindex(daily_active.index)-garch_cash.reindex(daily_active.index))
        hhi=h.assign(square=h.weight*h.weight).groupby('date').square.sum();t=cal.get_indexer(h.date);i=h.symbol.map(ids).to_numpy();w=h.weight.to_numpy()
        equity_weight=h.groupby('date').weight.sum()
        z=np.asarray(features[t,i],float);exposure={}
        for j,name in enumerate(names):
            good=np.isfinite(z[:,j]);group=pd.DataFrame({'date':h.date,'value':np.where(good,z[:,j]*w,0),'covered_weight':np.where(good,w,0)}).groupby('date').sum()
            daily=group.value/group.covered_weight.replace(0,np.nan)
            exposure['average_'+name]=float(daily.mean());exposure['coverage_'+name]=float(group.covered_weight.mean())
        status_counts=dec.status.value_counts().to_dict() if 'status' in dec else {}
        rows.append({'model':model,'mean_active_share_vs_GARCH':float(daily_active.mean()),'mean_effective_holdings':float((equity_weight*equity_weight/hhi).mean()),
          'mean_actual_holdings':float(nav.holdings.mean()),'arithmetic_annual_gross_market_return':float((nav.net_return+nav.cost_fraction).mean()*252),
          'arithmetic_annual_cost_drag':float(nav.cost_fraction.mean()*252),'mean_cash_weight':float(nav.cash_weight.mean()),
          'decisions':len(dec),'dynamic_decisions':int(dec.reason.ne('scheduled').sum()),'solver_status_counts':status_counts,
          'max_target_ES_budget_slack':float(dec.ES_budget_slack.max()),
          'dates_with_target_ES_budget_slack':int(dec.ES_budget_slack.gt(1e-6).sum()),**exposure})
    write_json(OUT/'evaluation/allocation_diagnostics.json',rows)

def audit():
    from .backtest import implementation_hash
    cal,_=metadata();checks=[];lock=read(OUT/'locked_selection.json');aversion=lock['common_risk_aversion']
    def add(name,ok,detail):checks.append({'check':name,'pass':bool(ok),'detail':detail})
    add('portfolio_selection_pre_test',pd.Timestamp(lock['development_end'])<pd.Timestamp('2020-01-01') and not lock['test_returns_used'],lock['development_end'])
    add('alpha_calibration_pre_test',not read(OUT/'alpha_calibration.json')['test_labels_used'],'Labels end <=2019-12-31')
    add('selection_current_implementation',lock['implementation_sha256']==implementation_hash(),'Same allocation and ledger implementation throughout')
    add('selection_current_configuration',lock['config_sha256']==sha256(CONFIG),'Same configuration')
    for path in (OUT/'gjr').glob('*/*.json'):
        r=read(path)
        if 'fit' in r:
            add('gjr_'+path.parent.name+'_'+path.stem,r['converged'] and pd.Timestamp(r['fit']['fit_cutoff'])<pd.Timestamp(r['fit']['first_effective_date']),
              'Converged quarter model fitted before first effective date')
    for path in sorted((OUT/'risk_cache').glob('*.json')):
        r=read(path);add('cache_'+path.stem,pd.Timestamp(r['risk_fit_cutoff'])<pd.Timestamp(r['date']) and pd.Timestamp(r['last_innovation_date'])<=pd.Timestamp(r['date']),r['risk_fit_cutoff'])
    for variant in ['Equal_weight','Alpha_only']+cfg()['risk_models']:
        folder=OUT/f'backtests/test/{variant}_lambda{aversion:g}';result=read(folder/'complete.json');nav=pd.read_parquet(folder/'nav.parquet')
        trades=pd.read_parquet(folder/'trades.parquet');decisions=pd.read_parquet(folder/'decisions.parquet');holdings=pd.read_parquet(folder/'holdings.parquet')
        add(variant+'_net_NAV_finite',np.isfinite(nav.nav).all() and nav.nav.gt(0).all(),'Daily after-cost simulated holdings NAV')
        add(variant+'_no_cash_borrowing',nav.cash_weight.ge(-1e-8).all(),'No margin or shorts')
        add(variant+'_holdings_long_only',holdings.weight.ge(-1e-10).all(),'Includes frozen entitlements')
        add(variant+'_target_fully_invested',np.allclose(decisions.target_sum,1,atol=1e-7),'Targets sum to one; fill residual cash recorded')
        add(variant+'_signals_lagged',pd.to_datetime(trades.decision_date).lt(pd.to_datetime(trades.execution_date)).all(),'No decision-close execution')
        add(variant+'_execution_allowed',trades.execution_can_trade.all(),'Actual session limit/status gates')
        add(variant+'_fees_applied',np.allclose(trades.fee,trades.notional*cfg()['cost_one_way'],atol=1e-10),'10bp on executed buy and sell notionals')
        add(variant+'_complete_calendar',len(nav)==len(cal[cal>=pd.Timestamp('2020-01-02')]),'No adverse days silently removed')
        add(variant+'_current_spec',result['spec']['implementation_sha256']==implementation_hash(),'Fresh code signature')
        add(variant+'_return_identity',np.allclose(np.cumprod(1+nav.net_return.to_numpy()),nav.nav.to_numpy(),atol=1e-9),'Net return compounds to NAV')
        sums=holdings.groupby('date').weight.sum().reindex(nav.date,fill_value=0).to_numpy()+nav.cash_weight.to_numpy()
        add(variant+'_holdings_cash_reconcile',np.allclose(sums,1,atol=3e-6),'Recorded non-dust positions plus cash')
        events=read(folder/'corporate_events.json');add(variant+'_no_premature_conversion_sales',all(not r.get('before_unlock_sale',False) for r in events),'New claims tradable only after delivery')
    # Ensure the accepted forecasts have not changed since this experiment loaded them.
    for record in read(OUT/'inputs/return_signal_provenance.json'):
        add('return_preserved_'+Path(record['path']).name,sha256(ROOT/record['path'])==record['sha256'],'Read-only accepted return forecasts')
    failed=[r for r in checks if not r['pass']];write_json(OUT/'audit.json',{'checks':len(checks),'passed':len(checks)-len(failed),'failed':failed,'results':checks})
    if failed:raise AssertionError(f'Portfolio audit failed: {failed}')
    return len(checks)

def run_evaluation():
    frame,navs=summaries();statistical_comparison(navs);risk_forecast_scores();stress_held_portfolios();valuation_sensitivity();allocation_diagnostics();count=audit()
    write_json(OUT/'evaluation_complete.json',{'complete':True,'audit_checks':count,'risk_object':'each strategy own actually simulated holdings','model_selection':'2018-2019 only'})
    log(f'Portfolio evaluation complete, {count} audit checks')

if __name__=='__main__':run_evaluation()
