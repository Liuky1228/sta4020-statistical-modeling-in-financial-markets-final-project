"""Historical version-aware company features; no final-vintage backfilling."""
from itertools import groupby
import numpy as np
import pandas as pd
from .core import ROOT,BASE,OUT,config,metadata,array,save_array,packed_missing,write_frame,write_json,log

FIELDS=['total_assets','total_liabilities','equity_parent_company','net_profit_parent_company','cash_flow_from_operating_activities','operating_revenue']

def fundamental_values(state,latest_q,min_quarters=6):
    used=set()
    def get(q,field):
        record=state.get(q,{}).get(field)
        if record is None:return np.nan
        value,source=record
        used.add(int(source));return value
    def ttm(q,field):
        current=get(q,field)
        if q%4==3:return current
        return current+get(q-q%4-1,field)-get(q-4,field)
    assets=get(latest_q,'total_assets');liabilities=get(latest_q,'total_liabilities')
    old_assets=get(latest_q-4,'total_assets')
    equity=get(latest_q,'equity_parent_company');old_equity=get(latest_q-4,'equity_parent_company')
    leverage=liabilities/assets if assets>0 and np.isfinite(liabilities) else np.nan
    profit=ttm(latest_q,'net_profit_parent_company')
    roe=profit/((equity+old_equity)/2) if equity>0 and old_equity>0 else np.nan
    ocf=ttm(latest_q,'cash_flow_from_operating_activities')
    cash=ocf/((assets+old_assets)/2) if assets>0 and old_assets>0 else np.nan
    growth=assets/old_assets-1 if assets>0 and old_assets>0 else np.nan
    quarter_roa=[]
    for q in range(latest_q-7,latest_q+1):
        income=get(q,'net_profit_parent_company')
        if q%4!=0:income-=get(q-1,'net_profit_parent_company')
        a=get(q,'total_assets');b=get(q-1,'total_assets')
        value=income/((a+b)/2) if a>0 and b>0 else np.nan
        if np.isfinite(value):quarter_roa.append(value)
    stability=float(np.std(quarter_roa,ddof=1)) if len(quarter_roa)>=min_quarters else np.nan
    return np.array([leverage,roe,cash,growth,stability],float),sorted(used),len(quarter_roa)

def financial_snapshots(finance,min_quarters=6):
    records=[]
    ordered=finance.sort_values(['order_book_id','available_from','info_date','if_adjusted','rice_create_tm','source_row_id'])
    quarter_ends={year*4+q-1:pd.Period(f'{year}Q{q}',freq='Q').end_time.normalize() for year in range(2000,2027) for q in range(1,5)}
    for symbol,g in ordered.groupby('order_book_id',sort=True):
        state={};latest=-1;max_info=pd.Timestamp.min
        for effective,rows in groupby(g.itertuples(index=False),key=lambda r:r.available_from):
            if pd.isna(effective):continue
            for row in rows:
                q=int(row.quarter[:4])*4+int(row.quarter[-1])-1
                latest=max(latest,q)
                max_info=max(max_info,row.info_date)
                values=state.setdefault(q,{})
                # A provider-null field supplies no replacement value: preserve the earlier
                # disclosed field version and its source ID, without copying future values.
                for field in FIELDS:
                    value=getattr(row,field)
                    if pd.notna(value) and np.isfinite(value):values[field]=(float(value),int(row.source_row_id))
            v,used,count=fundamental_values(state,latest,min_quarters)
            records.append({'symbol':symbol,'available_from':effective,'report_quarter_id':latest,'report_end':quarter_ends[latest],
              'knowledge_info_date_max':max_info,'used_source_row_ids':used,'quarter_roa_observations':count,
              'debt_to_assets':v[0],'roe_ttm':v[1],'ocf_to_avg_assets_ttm':v[2],'asset_growth_yoy':v[3],'quarterly_roa_std8':v[4]})
    return pd.DataFrame(records)

def industry_matrix(calendar,symbols):
    source=pd.read_parquet(BASE/'model_inputs/industry_intervals.parquet')
    codes=['UNKNOWN']+sorted(set(source.industry_code.dropna().astype(str)))
    mapping={v:i for i,v in enumerate(codes)};ids={s:i for i,s in enumerate(symbols)}
    output=np.zeros((len(calendar),len(symbols)),np.int16)
    for symbol,g in source.groupby('symbol',sort=False):
        if symbol not in ids:continue
        g=g.sort_values('start_date')
        positions=pd.DatetimeIndex(g.start_date).searchsorted(calendar,side='right')-1
        valid=positions>=0
        safe=np.maximum(positions,0)
        valid &=calendar.to_numpy()<pd.to_datetime(g.cancel_date).to_numpy()[safe]
        values=g.industry_code.astype(str).map(mapping).to_numpy(np.int16)
        output[valid,ids[symbol]]=values[safe[valid]]
    return output,codes

def capitalization_matrix(calendar,symbols,max_age=93):
    cap=pd.read_parquet(ROOT/'data/rqdata_extension/linked/mcap_monthly_extended.parquet')
    full=pd.DatetimeIndex(pd.read_parquet(ROOT/'data/rqdata_extension/baseline/trading_calendar.parquet').trade_date)
    full=full.union(pd.DatetimeIndex(pd.read_parquet(ROOT/'data/rqdata_extension/increment/calendar_increment.parquet').trade_date)).sort_values()
    labels=pd.DatetimeIndex(cap.index)
    mapped=full.searchsorted(labels,side='right')-1
    # A future labeled month must not be mapped backwards to the dataset cutoff.
    valid=(mapped>=0)&(labels<=calendar[-1])
    cap=cap.iloc[np.flatnonzero(valid)].copy()
    cap_dates=full[mapped[valid]]
    values=np.full((len(calendar),len(symbols)),np.nan)
    effective=np.full(values.shape,np.datetime64('NaT'),dtype='datetime64[ns]')
    for j,symbol in enumerate(symbols):
        code=symbol.replace('.XSHE','.SZ').replace('.XSHG','.SH')
        if code not in cap.columns:continue
        column=cap[code].to_numpy(float)
        known=np.isfinite(column)&(column>0)
        if not known.any():continue
        dates=cap_dates[known];available=column[known]
        p=dates.searchsorted(calendar,side='right')-1
        ok=p>=0;safe=np.maximum(p,0)
        ages=(calendar.to_numpy()-dates.to_numpy()[safe])/np.timedelta64(1,'D')
        ok&=ages<=max_age
        values[ok,j]=np.log(available[safe[ok]])
        effective[ok,j]=dates.to_numpy()[safe[ok]]
    return values,effective

def build_company_features():
    cfg=config();calendar,symbols=metadata();T,N=len(calendar),len(symbols)
    finance=pd.read_parquet(ROOT/'data/preprocessing_audit_20261109/financial_versions_clean.parquet')
    finance=finance[finance.available_from.notna()].copy()
    snaps=financial_snapshots(finance,cfg['quarterly_earnings_instability_minimum'])
    assert snaps.knowledge_info_date_max.lt(snaps.available_from).all()
    snaps.insert(0,'snapshot_id',np.arange(len(snaps),dtype=np.int32))
    write_frame(OUT/'company/financial_snapshots.parquet',snaps)
    features=np.full((T,N,6),np.nan,dtype=np.float32)
    snapshot_idx=np.full((T,N),-1,np.int32)
    age=np.full((T,N),-1,np.int16)
    position={s:j for j,s in enumerate(symbols)}
    for symbol,g in snaps.groupby('symbol',sort=False):
        if symbol not in position:continue
        g=g.sort_values('available_from');j=position[symbol]
        p=pd.DatetimeIndex(g.available_from).searchsorted(calendar,side='right')-1
        known=p>=0;safe=np.maximum(p,0)
        report_age=((calendar.to_numpy()-g.report_end.to_numpy()[safe])/np.timedelta64(1,'D')).astype(np.int32)
        valid=known&(report_age>=0)&(report_age<=cfg['financial_maximum_report_age_calendar_days'])
        values=g[cfg['company_features'][1:]].to_numpy(np.float32)
        features[valid,j,1:]=values[safe[valid]]
        snapshot_idx[known,j]=g.snapshot_id.to_numpy(np.int32)[safe[known]]
        age[known,j]=report_age[known]
    size,size_date=capitalization_matrix(calendar,symbols,cfg['market_cap_maximum_age_calendar_days'])
    features[:,:,0]=size
    industry,codes=industry_matrix(calendar,symbols)
    listed=array('listed');membership=array('membership')
    features[~listed]=np.nan
    save_array('company_features6',features);save_array('company_snapshot_id',snapshot_idx)
    save_array('company_report_age_days',age);save_array('industry_id',industry)
    save_array('market_cap_effective_date',size_date)
    yearly=[]
    for year in sorted(set(calendar.year)):
        ti,si=np.where(listed&(calendar.year==year)[:,None])
        v=features[ti,si]
        f=pd.DataFrame(v,columns=cfg['company_features'])
        f.insert(0,'row_id',ti.astype(np.int64)*N+si)
        f.insert(1,'symbol',np.array(symbols)[si]);f.insert(2,'decision_date',calendar[ti])
        f['snapshot_id']=snapshot_idx[ti,si];f['report_age_days']=age[ti,si]
        f['market_cap_effective_date']=size_date[ti,si]
        f['industry_id']=industry[ti,si]
        f['industry_code']=pd.Categorical(np.array(codes)[industry[ti,si]],categories=codes)
        f['missing_mask']=packed_missing(v);f['in_csi800']=membership[ti,si]
        write_frame(OUT/f'company/company_{year}.parquet',f)
        relevant=membership[ti,si]
        yearly.append({'year':int(year),'listed_rows':len(f),'member_rows':int(relevant.sum()),
          'member_missing_fraction':{name:float(np.isnan(v[relevant,k]).mean()) if relevant.any() else None for k,name in enumerate(cfg['company_features'])},
          'member_unknown_industry':int((relevant&(industry[ti,si]==0)).sum())})
        log(f'PIT company {year}: {len(f):,} listed-day rows')
    write_json(OUT/'company/metadata.json',{'feature_order':cfg['company_features'],'industry_codes':codes,'snapshot_count':len(snaps),
      'version_selection':'Last disclosed non-null value per field within report quarter; newer comparative quarters never reduce the latest report quarter',
      'financial_available':cfg['financial_available'],'market_cap_available':'Actual last exchange session of labeled month, then causal as-of carry with maximum age',
      'negative_earnings_cashflows':'Retained','nonpositive_asset_equity_denominators':'Ratio missing, never coerced positive','annual':yearly})
