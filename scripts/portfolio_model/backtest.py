"""Actual-holdings backtests with delayed execution and common portfolio rules."""
import time,hashlib
import numpy as np
import pandas as pd
from .core import *
from .ledger import Book
from .scenarios import Risks
from .optimizer import solve

def implementation_hash():
    h=hashlib.sha256()
    for name in ('core.py','ledger.py','scenarios.py','optimizer.py','backtest.py'):
        h.update((ROOT/'scripts/portfolio_model'/name).read_bytes())
    return h.hexdigest()

def performance(frame):
    r=frame.net_return.to_numpy(float);rf=frame.rf_return.to_numpy(float);n=len(r);nav=frame.nav.to_numpy(float)
    equity=np.r_[1.,np.cumprod(1+r)];dd=1-equity/np.maximum.accumulate(equity);vol=float(np.std(r,ddof=1)*np.sqrt(252)) if n>1 else 0.
    excess=r-rf;ev=float(np.std(excess,ddof=1)) if n>1 else 0.
    return {'observations':n,'total_return':float(equity[-1]-1),'annualized_return':float(equity[-1]**(252/max(n,1))-1),
      'annualized_volatility':vol,'Sharpe':float(np.mean(excess)/ev*np.sqrt(252)) if ev>0 else None,
      'maximum_drawdown':float(dd.max()),'average_cash_weight':float(frame.cash_weight.mean()),
      'annualized_gross_turnover':float(frame.turnover_fraction.sum()*252/max(n,1)),
      'sum_cost_fraction_of_previous_NAV':float(frame.cost_fraction.sum()),'max_stale_weight':float(frame.stale_weight.max()),
      'max_pending_entitlement_weight':float(frame.pending_weight.max())}

def actual_daily_forecast(data,risks,t,model,current,cache,cash_weight):
    idx=cache['idx'];held=current[idx]>1e-10;local=idx[held];w=current[local]
    if current.sum()-w.sum()>1e-7:return None
    h=risks.daily_h(t,model,local);u=cache['innovation_template'][:,held].astype(float)
    cash_return=data.rf[t+1]*cash_weight if t+1<data.T else 0.
    p=np.expm1(u*np.sqrt(h))@w+cash_return;mean=float(p.mean());raw=-p;un=-p+mean
    row={'decision_date':data.cal[t],'model':model,'template_date':data.cal[int(cache['history_end'])],
      'equity_weight':float(current.sum()),'forecast_sigma1':float(p.std(ddof=1)),'scenario_mean':mean}
    for q in (.95,.99):
        v,e=loss_tail(raw,q);vu,eu=loss_tail(un,q)
        row.update({f'raw_VaR{int(q*100)}':v,f'raw_ES{int(q*100)}':e,f'unexpected_VaR{int(q*100)}':vu,f'unexpected_ES{int(q*100)}':eu})
    return row

def run_backtest(data,risks,phase,variant,risk_aversion,slope,save_details=False,*,risk_model_override=None):
    if phase=='development':first=data.cal.searchsorted(pd.Timestamp('2018-01-08'));last=data.cal.searchsorted(pd.Timestamp('2019-12-31'))
    else:first=data.cal.searchsorted(pd.Timestamp('2020-01-02'));last=data.T-1
    path=OUT/f'backtests/{phase}/{variant}_lambda{risk_aversion:g}';done=path/'complete.json'
    spec={'phase':phase,'variant':variant,'risk_aversion':risk_aversion,'alpha_slope':slope,
      'config_sha256':sha256(CONFIG),'implementation_sha256':implementation_hash(),'save_details':save_details}
    if risk_model_override is not None:
        spec['risk_model_override'] = risk_model_override
        spec['risk_provider_fingerprint'] = risks.fingerprint
    if done.exists() and read(done)['spec']==spec:return read(done)
    path.mkdir(parents=True,exist_ok=True);started=time.monotonic();c=cfg();book=Book(data)
    model=variant if variant in c['risk_models'] else 'GARCH';eq=variant=='Equal_weight';alpha_only=variant=='Alpha_only'
    if risk_model_override is not None:
        model = risk_model_override
    queue=None;queue_reason=None;cache=None;last_decision=first-999;nav_before=1.;navrows=[];holdrows=[];decisions=[];forecasts=[];previous_forecast=None
    previous_stale=False
    for t in range(first,last+1):
        if t>first:book.cash*=1+data.rf[t]
        book.actions(t);pretrade=book.nav(t)
        if previous_forecast is not None:
            previous_forecast['outcome_date']=data.cal[t];previous_forecast['actual_market_loss']=float(-(pretrade/nav_before-1));previous_forecast['outcome_complete']=True
            previous_forecast['actual_net_loss']=None
        trade=book.execute(t,queue,decision=t-1,reason=queue_reason or 'scheduled');nav=book.nav(t);w=book.weights(t);values=book.values(t)
        stale=(data.a('valuation_stale_sessions')[t]>0)&(book.units>1e-15)
        pending_value=sum(e['value'] for e in book.pending);stale_value=float(values[stale].sum())
        external_value=sum(e['value'] for e in book.pending if e.get('external_unquoted',False))
        for e in book.pending:
            if not data.a('observed')[t,e['new']]:stale_value+=e['value']
        stale_flag=stale_value>1e-10
        if previous_forecast is not None:
            previous_forecast['actual_net_loss']=float(-(nav/nav_before-1));previous_forecast['fresh_marks']=not (previous_stale or stale_flag)
        row={'date':data.cal[t],'nav':nav,'net_return':float(nav/nav_before-1),
          'rf_return':float(data.rf[t]) if t>first else 0.,'cash_weight':float(book.cash/nav),
          'holdings':int((values>1e-8).sum()),'stale_weight':stale_value/nav,'pending_weight':pending_value/nav,
          'external_unquoted_rights_value':external_value,'NAV_external_rights_zero_sensitivity':nav-external_value,
          'turnover_fraction':trade['executed_notional']/nav_before,'cost_fraction':trade['fees']/nav_before,
          'blocked_buy_fraction':trade['blocked_buy_notional']/nav_before,'blocked_sell_fraction':trade['blocked_sell_notional']/nav_before,
          'executed_rebalance':queue is not None}
        navrows.append(row);queue=None;queue_reason=None;book.set_exits(t)
        if cache is not None:
            covered=np.zeros(data.N,bool);covered[cache['idx']]=True
            if w[~covered].sum()>1e-8:cache=risks.get(t)
        if save_details:
            for i in np.flatnonzero(values>1e-8):holdrows.append({'date':data.cal[t],'symbol':data.symbols[i],'weight':float(w[i]),'value':float(values[i]),'pending_proxy':any(e['old']==i for e in book.pending)})
        scheduled=t in data.regular;trigger=False;trigger_reason=None;ratio=0.
        eligible=data.eligible(t);eligible_idx=np.flatnonzero(eligible)
        if not eq and c['dynamic_rebalance'] and cache is not None and t-last_decision>=c['trigger_cooldown_sessions']:
            universe=np.union1d(eligible_idx,np.flatnonzero(w>1e-9))
            wp=w[universe];ref=eligible[universe].astype(float);ref/=max(ref.sum(),1)
            if risk_model_override is None:
                h=risks.daily_h(t,model,universe);rho=float(cache['rho'])
                def variance(x):return rho*np.sum(x*np.sqrt(h))**2+(1-rho)*np.sum(x*x*h)
                portfolio_variance, reference_variance = variance(wp), variance(ref)
            else:
                portfolio_variance, reference_variance = risks.monitor_variances(t, universe, wp, ref)
            ratio=float(np.sqrt(portfolio_variance/max(reference_variance,1e-20)))
            if not alpha_only and ratio>c['risk_trigger_portfolio_to_reference_daily_sigma']:trigger=True;trigger_reason='risk'
            elif book.cash/nav>c['cash_reinvestment_trigger']:trigger=True;trigger_reason='cash'
            elif w.max()>c['stock_cap']*c['concentration_trigger_multiple']:trigger=True;trigger_reason='concentration'
        if scheduled or trigger:
            if len(eligible_idx)<40:raise ValueError('Insufficient decision-day eligible assets')
            if eq:
                frozen=book.frozen(t);target=np.where(frozen,w,0);free=eligible&~frozen
                target[free]+=(1-target.sum())/free.sum();info={'target_turnover_l1':float(np.abs(target-w).sum()),'forecast_sigma21':None,'forecast_unexpected_ES95':None,'ES_budget_slack':0.}
                # The same risk distribution diagnoses the equal-weight strategy, without influencing its weights.
                cache=risks.get(t)
            else:
                cache=risks.get(t);frozen=book.frozen(t)
                aversion=risk_aversion*(c['trigger_risk_aversion_multiple'] if trigger and trigger_reason=='risk' else 1)
                target,info=solve(data,t,cache,w,frozen,model,aversion,slope,alpha_only)
            queue=target;queue_reason='scheduled' if scheduled else trigger_reason;last_decision=t
            decisions.append({'decision_date':data.cal[t],'execution_date':data.cal[t+1] if t+1<data.T else pd.NaT,
              'reason':queue_reason,'monitor_sigma_ratio':ratio,'target_sum':float(target.sum()),'minimum_target_weight':float(target.min()),
              'target_holdings':int((target>1e-6).sum()),'risk_model':model,'signal_max_date':data.cal[t],**info})
        if cache is not None:
            if risk_model_override is None:
                forecast=actual_daily_forecast(data,risks,t,model,w,cache,float(book.cash/nav))
            else:
                forecast=risks.actual_daily_forecast(t,model,w,cache,float(book.cash/nav))
            if forecast is not None:
                forecast.update({'variant':variant,'outcome_complete':False,'pending_entitlement_weight':pending_value/nav,'stale_weight_at_decision':stale_value/nav})
                forecasts.append(forecast);previous_forecast=forecast
            else:previous_forecast=None
        nav_before=nav;previous_stale=stale_flag
    frame=pd.DataFrame(navrows);write_frame(path/'nav.parquet',frame);write_frame(path/'decisions.parquet',pd.DataFrame(decisions))
    write_frame(path/'daily_actual_holdings_risk.parquet',pd.DataFrame(forecasts));write_frame(path/'trades.parquet',pd.DataFrame(book.trades))
    if save_details:write_frame(path/'holdings.parquet',pd.DataFrame(holdrows))
    write_json(path/'corporate_events.json',book.event_log)
    metrics={}
    if phase=='development':metrics['development']=performance(frame.iloc[1:])
    else:
        for label,years in [('primary_OOS',list(range(2020,2026))),('confirmation',[2026]),('full_OOS',list(range(2020,2027)))]:
            sub=frame[frame.date.dt.year.isin(years)].copy()
            if len(sub) and sub.index[0]==0:sub=sub.iloc[1:]
            metrics[label]=performance(sub)
        for year,sub in frame.groupby(frame.date.dt.year):
            if sub.index[0]==0:sub=sub.iloc[1:]
            metrics[str(year)]=performance(sub)
    result={'complete':True,'spec':spec,'metrics':metrics,'trades':len(book.trades),'decisions':len(decisions),
      'scheduled_decisions':sum(a['reason']=='scheduled' for a in decisions),'dynamic_decisions':sum(a['reason']!='scheduled' for a in decisions),
      'corporate_events':len(book.event_log),'pending_final':len(book.pending),'runtime_seconds':time.monotonic()-started,
      'initial_date':str(data.cal[first].date()),'final_date':str(data.cal[last].date()),'portfolio_is_actual_executed_strategy':True}
    write_json(done,result);log(f'backtest {phase} {variant} lambda={risk_aversion:g} complete ({time.monotonic()-started:.1f}s)')
    return result

def development(data,risks,slope):
    rows=[];results={}
    for aversion in cfg()['risk_aversion_candidates']:
        group=[]
        for model in cfg()['risk_models']:
            result=run_backtest(data,risks,'development',model,aversion,slope);metric=result['metrics']['development']
            rows.append({'model':model,'risk_aversion':aversion,**metric});group.append(metric['Sharpe'])
        results[str(aversion)]=float(np.mean(group))
    frame=pd.DataFrame(rows);write_frame(OUT/'development_comparison.parquet',frame)
    selected=float(max(results,key=results.get));chosen=frame[frame.risk_aversion.eq(selected)].sort_values('Sharpe',ascending=False).iloc[0].model
    lock={'common_risk_aversion':selected,'selected_risk_model':chosen,'average_development_Sharpe':results,
      'development_end':'2019-12-31','test_returns_used':False,'config_sha256':sha256(CONFIG),'implementation_sha256':implementation_hash()}
    if (OUT/'locked_selection.json').exists():
        old=read(OUT/'locked_selection.json')
        if old['implementation_sha256']==lock['implementation_sha256'] and old!=lock:raise ValueError('Selection changed under identical implementation')
    write_json(OUT/'locked_selection.json',lock);return lock

