"""Risk outcome/X lag, execution masks, causal marks, and terminal event queue."""
import numpy as np
import pandas as pd
from .core import ROOT,BASE,OUT,config,metadata,array,save_array,causal_valuation,write_frame,write_json,log

def build_events(calendar,symbols):
    vendor=pd.read_parquet(ROOT/'data/preprocessing_supplement/raw/share_transformations.parquet')
    official=pd.read_parquet(BASE/'model_inputs/security_transition_events.parquet')
    rows=[]
    for r in vendor.itertuples(index=False):
        rows.append({'old_symbol':r.predecessor,'new_symbol':r.successor,'effective_date':r.effective_date,
          'new_shares_per_old_share':r.share_conversion_ratio,'event_type':r.event,'source':'RQData share_transformation',
          'discretionary':bool(r.discretionary_execution),'official_source_url':None,
          'new_code_first_trading_date':pd.NaT,'ratio_conflict':False})
    for r in official.itertuples(index=False):
        existing=[a for a in rows if a['old_symbol']==r.old_symbol]
        if existing:
            e=existing[0];e['ratio_conflict']=not np.isclose(e['new_shares_per_old_share'],r.new_shares_per_old_share,atol=1e-7)
            e['official_source_url']=r.source_url;e['new_code_first_trading_date']=r.new_code_first_trading_date
            e['official_end_exclusive']=r.old_code_end_exclusive
        else:
            rows.append({'old_symbol':r.old_symbol,'new_symbol':r.new_symbol,'effective_date':r.old_code_end_exclusive,
              'new_shares_per_old_share':r.new_shares_per_old_share,'event_type':r.event_type,
              'source':'reviewed exchange/company announcement','discretionary':False,'official_source_url':r.source_url,
              'new_code_first_trading_date':r.new_code_first_trading_date,'ratio_conflict':False})
    events=pd.DataFrame(rows)
    for column in ['effective_date','new_code_first_trading_date','official_end_exclusive']:
        events[column]=pd.to_datetime(events[column],errors='coerce')
    events=events.sort_values(['effective_date','old_symbol'])
    events['usable_conversion_instruction']=~events.ratio_conflict&~events.discretionary
    events['use_as_predictor']=False
    write_frame(OUT/'events/share_conversion_instructions.parquet',events)
    master=pd.read_parquet(BASE/'downloaded/security_master_pool.parquet')
    master['terminal_date']=pd.to_datetime(master.de_listed_date,errors='coerce')
    membership=array('membership');observed=array('observed');ids={s:i for i,s in enumerate(symbols)}
    terminals=[]
    for r in master[master.terminal_date.notna()&master.terminal_date.le(calendar[-1])].itertuples(index=False):
        i=ids[r.symbol];member=np.flatnonzero(membership[:,i]);quotes=np.flatnonzero(observed[:,i])
        e=events[events.old_symbol.eq(r.symbol)]
        instruction=bool(len(e) and e.usable_conversion_instruction.iloc[0])
        terminals.append({'symbol':r.symbol,'name':r.display_name,'terminal_date':r.terminal_date,
          'last_member_date':calendar[member[-1]] if len(member) else pd.NaT,
          'last_observed_date':calendar[quotes[-1]] if len(quotes) else pd.NaT,
          'has_conversion_instruction':instruction,
          'successor':e.new_symbol.iloc[0] if len(e) else None,
          'resolution_status':'conversion_instruction_available_ledger_application_required' if instruction else 'terminal_payout_or_conversion_unresolved',
          'if_held':'Require explicit event handling; default mark_to_market fails closed without a valid mark',
          'automatically_assume_zero_payout':False})
    queue=pd.DataFrame(terminals)
    write_frame(OUT/'events/terminal_event_queue.parquet',queue)
    write_json(OUT/'events/metadata.json',{'conversion_instructions':len(events),'ratio_conflicts':int(events.ratio_conflict.sum()),
      'terminal_codes':len(queue),'unresolved_terminal_codes':int((~queue.has_conversion_instruction).sum()),
      'primary_OOS_unresolved_codes_last_member_since2020':int((~queue.has_conversion_instruction&queue.last_member_date.ge('2020-01-01')).sum()),
      'nonquoted_intermediate_successor':'600849.XSHG has no quote; resolve chained conversion before valuation, never invent an intermediate market price',
      'accounting_only':'Event records are ex-post bookkeeping instructions, never predictors; discretionary rights require separate election handling',
      'ordinary_dividends_and_splits':'Source events retained in raw bundle; adjusted-return research units already embed them, do not credit twice'})

def build_risk_inputs():
    cfg=config();calendar,symbols=metadata();T,N=len(calendar),len(symbols)
    C=array('adjusted_close');obs=array('observed');listed=array('listed');member=array('membership')
    marks,age=causal_valuation(C,obs,listed)
    save_array('valuation_adjusted_close',marks);save_array('valuation_stale_sessions',age)
    raw=array('raw_close');up=array('limit_up');down=array('limit_down')
    known=array('status_known');halt=array('is_suspended');st=array('is_st')
    valid_limits=np.isfinite(up)&np.isfinite(down)&(up>=down)&(down>0)
    # Half-tick tolerance allows vendor floating representation, not a reference limit conflict.
    reference_conflict=obs&valid_limits&((raw>up+.005)|(raw<down-.005))
    base=obs&listed&known&~halt&valid_limits&~reference_conflict
    buy=base&~st&(raw<up-.005);sell=base&(raw>down+.005)
    save_array('can_buy',buy);save_array('can_sell',sell)
    save_array('limit_reference_conflict',reference_conflict)
    returns=array('log_return_one_day');gap=array('gap_log_return');interval=array('return_interval_sessions')
    industries=array('industry_id');reportage=array('company_report_age_days')
    annual=[]
    for year in sorted(set(calendar.year)):
        ti,si=np.where(listed&(calendar.year==year)[:,None]);rid=ti.astype(np.int64)*N+si
        f=pd.DataFrame({'row_id':rid,'symbol':np.asarray(symbols)[si],'date':calendar[ti],
          'observed_close':obs[ti,si],'listed':listed[ti,si],'in_csi800':member[ti,si],
          'adjusted_close':C[ti,si],'valuation_close':marks[ti,si],'stale_sessions':age[ti,si],
          'one_day_log_return':returns[ti,si],'gap_log_return':gap[ti,si],'return_interval_sessions':interval[ti,si],
          'company_predictor_row_id':np.where(ti>0,(ti.astype(np.int64)-1)*N+si,-1),
          'predictor_date':[calendar[t-1] if t>0 else pd.NaT for t in ti],
          'in_pool_at_previous_close':np.where(ti>0,member[np.maximum(ti-1,0),si],False),
          'can_buy':buy[ti,si],'can_sell':sell[ti,si],
          'status_known':known[ti,si],'is_st':st[ti,si],'is_suspended':halt[ti,si],
          'limit_reference_conflict':reference_conflict[ti,si],
          'industry_id_current':industries[ti,si],'financial_report_age_days':reportage[ti,si]})
        write_frame(OUT/f'risk/risk_execution_{year}.parquet',f)
        annual.append({'year':int(year),'listed_day_rows':len(f),'one_day_returns':int(f.one_day_log_return.notna().sum()),
          'multi_session_gaps':int(f.return_interval_sessions.gt(1).sum()),
          'stale_marks':int(f.stale_sessions.gt(0).sum()),'reference_conflicts':int(f.limit_reference_conflict.sum())})
        log(f'risk/execution {year}: {len(f):,} rows')
    finalize_risk_inputs(annual)

def finalize_risk_inputs(annual=None):
    cfg=config();calendar,symbols=metadata()
    if annual is None:
        annual=[]
        for p in sorted((OUT/'risk').glob('risk_execution_*.parquet')):
            f=pd.read_parquet(p,columns=['one_day_log_return','return_interval_sessions','stale_sessions','limit_reference_conflict'])
            annual.append({'year':int(p.stem.split('_')[-1]),'listed_day_rows':len(f),
              'one_day_returns':int(f.one_day_log_return.notna().sum()),'multi_session_gaps':int(f.return_interval_sessions.gt(1).sum()),
              'stale_marks':int(f.stale_sessions.gt(0).sum()),'reference_conflicts':int(f.limit_reference_conflict.sum())})
    build_events(calendar,symbols)
    write_json(OUT/'risk/metadata.json',{'annual':annual,'company_X_alignment':'Return dated s uses company_predictor_row_id for s-1, never same-day newly disclosed X',
      'GARCH_gap_handling':'Do not treat a resumption return spanning k sessions as one-day innovation, and do not fill suspensions with zero returns. A later model must use missing-observation filtering or interval likelihood.',
      'correlation_margins':'Pairwise missing returns retained; shrink and enforce PSD in the later correlation/Copula model',
      'risk_window_sessions':{k:cfg[k] for k in ['risk_parameter_lookback_sessions','correlation_lookback_sessions','marginal_lookback_sessions','EVT_lookback_sessions']},
      'valuation_rule':cfg['valuation'],'accounting':cfg['accounting'],'execution':cfg['execution'],
      'execution_masks':'Actual execution-day observed close/status/limits; never use these future masks to select decision-day inference origins',
      'price_limits':'Close exactly at upper limit blocks buy, lower limit blocks sell; close-only data cannot prove intraday execution',
      'fees':{'one_way_rate':cfg['one_way_cost_rate'],'semantics':cfg['cost_semantics']},
      'cash_proxy':'Existing government 3M yield proxy, prior known yield and calendar-day accrual. Do not claim an executable cash instrument.',
      'strategy_ledger':'Not generated before strategy weights exist. accounting.py provides mark, rebalance, fees and conversion primitives; a full backtest must apply terminal events explicitly.'})
