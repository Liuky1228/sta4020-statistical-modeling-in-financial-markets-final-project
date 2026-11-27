"""Build aligned raw/adjusted quote matrices and causal valuation inputs."""
import gc
import json
import numpy as np
import pandas as pd
from .core import ROOT,BASE,OUT,config,log,write_json,save_array,sha256

def build_market():
    cfg=config()
    calendar=pd.DatetimeIndex(pd.read_parquet(BASE/'downloaded/calendar.parquet').trade_date)
    master=pd.read_parquet(BASE/'downloaded/security_master_pool.parquet').sort_values('symbol').reset_index(drop=True)
    symbols=master.symbol.tolist();T,N=len(calendar),len(symbols)
    index={s:i for i,s in enumerate(symbols)}
    shape=(T,N)
    raw_close=np.full(shape,np.nan);observed=np.zeros(shape,bool)
    status_known=np.zeros(shape,bool);st=np.zeros(shape,bool);suspended=np.zeros(shape,bool)
    limit_up=np.full(shape,np.nan);limit_down=np.full(shape,np.nan)
    core_present=np.zeros(shape,bool)
    core_values={f:np.full(shape,np.nan) for f in ['open','high','low','volume','amount']}
    checked=[]
    def apply(f,is_core=False,overwrite=True):
        valid=f.symbol.isin(index)&f.trade_date.isin(calendar)
        f=f.loc[valid]
        ti=calendar.get_indexer(pd.DatetimeIndex(f.trade_date));si=f.symbol.map(index).to_numpy(int)
        use=np.ones(len(f),bool) if overwrite else ~np.isfinite(raw_close[ti,si])&~status_known[ti,si]
        f=f.loc[use];ti=ti[use];si=si[use]
        raw_close[ti,si]=f.close.to_numpy(float)
        observed[ti,si]=f.has_price_observation.fillna(False).to_numpy(bool)
        known=f.is_st.notna()&f.is_suspended.notna()
        status_known[ti,si]=known.to_numpy(bool)
        st[ti,si]=f.is_st.fillna(False).to_numpy(bool)
        suspended[ti,si]=f.is_suspended.fillna(False).to_numpy(bool)
        for a,name in [(limit_up,'limit_up'),(limit_down,'limit_down')]:
            a[ti,si]=f[name].to_numpy(float)
        if is_core:
            core_present[ti,si]=True
            for field,a in core_values.items():
                a[ti,si]=f[field].to_numpy(float)
    cols=['symbol','trade_date','close','has_price_observation','is_st','is_suspended','limit_up','limit_down']
    # Extra historical dates are disjoint from the old CSI800 core panel.
    supplement=ROOT/'data/preprocessing_supplement'
    metadata=json.loads((supplement/'export_result.json').read_text('utf-8'))
    for e in metadata['export_manifest']:
        path=supplement/'raw'/e['file']
        assert path.exists() and sha256(path)==e['sha256'],path
        checked.append({'path':str(path.relative_to(ROOT)),'sha256':e['sha256']})
    for p in sorted((supplement/'raw').glob('close_status_backfill_*.parquet')):
        apply(pd.read_parquet(p,columns=cols))
    early=supplement/'raw/early_increment_status_backfill.parquet'
    if early.exists():
        apply(pd.read_parquet(early,columns=cols))
    # Post-2024 incremental quotes contain the whole available pool history, even after exit.
    for p in sorted((ROOT/'data/rqdata_extension/increment').glob('price_increment_*.parquet')):
        year=int(p.stem.split('_')[-1])
        price=pd.read_parquet(p,columns=['symbol','trade_date','close','has_price_observation','limit_up','limit_down'])
        status=pd.read_parquet(ROOT/f'data/rqdata_extension/increment/status_increment_{year}.parquet',columns=['symbol','trade_date','is_st','is_suspended'])
        price=price[price.symbol.isin(index)]
        joined=price.merge(status,on=['symbol','trade_date'],how='left',validate='one_to_one')
        apply(joined,overwrite=False)
        del joined,price,status
    for p in sorted((BASE/'model_inputs').glob('daily_panel_*.parquet')):
        apply(pd.read_parquet(p,columns=cols+list(core_values)),is_core=True)
    dates=calendar.to_numpy(dtype='datetime64[ns]')[:,None]
    first=pd.to_datetime(master.listed_date,errors='coerce').to_numpy(dtype='datetime64[ns]')[None,:]
    last=pd.to_datetime(master.de_listed_date,format='%Y-%m-%d',errors='coerce').to_numpy(dtype='datetime64[ns]')[None,:]
    listed=(dates>=first)&(np.isnat(last)|(dates<last))
    observed_outside=int((observed&~listed).sum())
    observed &=listed&np.isfinite(raw_close)&(raw_close>0)
    raw_close[~observed]=np.nan
    events=pd.read_parquet(BASE/'downloaded/adjustment_event_history.parquet').sort_values(['symbol','ex_date'])
    factor=np.ones(shape)
    for symbol,g in events.groupby('symbol',sort=False):
        if symbol not in index:
            continue
        positions=pd.DatetimeIndex(g.ex_date).searchsorted(calendar,side='right')-1
        good=positions>=0
        factor[good,index[symbol]]=g.ex_cum_factor.to_numpy(float)[positions[good]]
    assert np.isfinite(factor).all() and (factor>0).all()
    adjusted=raw_close*factor
    membership=np.zeros(shape,bool)
    m=pd.read_parquet(BASE/'downloaded/csi800_membership_daily.parquet')
    membership[calendar.get_indexer(m.trade_date),m.symbol.map(index).to_numpy(int)]=True
    for name,a in [('raw_close',raw_close),('adjusted_close',adjusted),('observed',observed),('listed',listed),
        ('status_known',status_known),('is_st',st),('is_suspended',suspended),('limit_up',limit_up),('limit_down',limit_down),
        ('core_present',core_present),('factor',factor),('membership',membership)]:
        save_array(name,a)
    for field,a in core_values.items():
        if field in ['open','high','low']:
            a*=factor
        a[~observed]=np.nan
        save_array('adjusted_'+field if field in ['open','high','low'] else field,a)
    meta={'calendar':calendar.strftime('%Y-%m-%d').tolist(),'symbols':symbols,'shape':[T,N],
      'configuration_sha256':sha256(ROOT/'config/preprocessing_v1.json'),'cutoff':cfg['cutoff'],'raw_price_adjust_type':'none',
      'core_rows':int(core_present.sum()),'observed_full_history_rows':int(observed.sum()),'listed_rows':int(listed.sum()),
      'observed_outside_listing_rows_quarantined':observed_outside,'supplement_hashes_checked':checked,
      'sources':{'core_manifest_sha256':sha256(BASE/'model_input_manifest.json'),'financial_versions_sha256':sha256(ROOT/'data/preprocessing_audit_20261109/financial_versions_clean.parquet')}}
    write_json(OUT/'metadata.json',meta)
    log(f'Aligned quotes: {T} sessions, {N} codes, {observed.sum():,} genuine full-history quotes')
    del core_values
    gc.collect()
