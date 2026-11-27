"""Post-hoc diagnostics of frozen forecasts; does not fit or change any model."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from return_model.evaluate import hac_mean_test

DEST=ROOT/'output/return_incremental_review_20261110'
SEED=4020
SOURCES={}

def read(rel,columns=None):
    p=ROOT/rel
    SOURCES[rel]=hashlib.sha256(p.read_bytes()).hexdigest()
    return pd.read_parquet(p,columns=columns)

def stats(x,indices):
    x=np.asarray(x,dtype=np.float64)
    return {'HAC21':hac_mean_test(x,21),'HAC63':hac_mean_test(x,63),
            'paired_circular_block63_CI95':np.quantile(x[indices].mean(1),[.025,.975]).tolist()}

def main():
    DEST.mkdir(parents=True,exist_ok=True)
    rows=[]
    for year in range(2020,2027):
        p=read(f'output/return_v1/predictions/predictions_{year}.parquet',
               ['row_id','decision_date','target_end_date','S3_label_valid','return_21_simple','predicted_return_21_simple'])
        b=read(f'output/return_v1/baselines/baselines_{year}.parquet',['row_id','linear_ridge'])
        p=p.merge(b,on='row_id',validate='one_to_one')
        cutoff='2025-12-31' if year<2026 else '2026-11-06'
        for date,g in p.groupby('decision_date',sort=True):
            # A prospective score projection uses the entire known decision-day
            # universe. Future endpoint availability is used only to score it.
            observed=(g.S3_label_valid&g.target_end_date.le(cutoff)).to_numpy()
            if observed.sum()<3:continue
            all_d=g.predicted_return_21_simple.to_numpy(dtype=np.float64)
            all_l=g.linear_ridge.to_numpy(dtype=np.float64)
            safe={}
            for label,values in [('level',[all_d,all_l]),('rank',[rankdata(all_d),rankdata(all_l)])]:
                a,c=[(v-v.mean())/v.std() for v in values]
                safe[label]=a-(a@c/len(c))*c
            g=g.loc[observed]
            y=g.return_21_simple.to_numpy(dtype=np.float64)
            d=g.predicted_return_21_simple.to_numpy(dtype=np.float64)
            l=g.linear_ridge.to_numpy(dtype=np.float64)
            assert np.isfinite(np.column_stack([y,d,l])).all()
            row={'decision_date':date,'year':year,'stocks':len(g)}
            row['known_universe_incremental_IC']=float(np.corrcoef(safe['level'][observed],y)[0,1])
            row['known_universe_rank_incremental_IC']=float(np.corrcoef(safe['rank'][observed],rankdata(y))[0,1])
            for label,values in [('level',[d,l,y]),('rank',[rankdata(d),rankdata(l),rankdata(y)])]:
                a,c,z=[(v-v.mean())/v.std() for v in values]
                rho=float(a@c/len(a))
                u=a-rho*c
                v=z-(z@c/len(c))*c
                assert abs(u.mean())<1e-10 and abs(u@c/len(c))<1e-10
                row[label+'_D_L_correlation']=rho
                row[label+'_incremental_IC']=float(np.corrcoef(u,z)[0,1])
                row[label+'_partial_IC']=float(np.corrcoef(u,v)[0,1])
            rows.append(row)
    f=pd.DataFrame(rows)
    f.to_csv(DEST/'daily_forecast_orthogonalization.csv',index=False)
    yearly=f.groupby('year').mean(numeric_only=True).reset_index()
    yearly.to_csv(DEST/'annual_forecast_orthogonalization.csv',index=False)
    rng=np.random.default_rng(SEED);periods=[]
    for panel,mask in [('primary_OOS_2020_2025',f.year.le(2025)),('confirmation_2026',f.year.eq(2026))]:
        q=f[mask].reset_index(drop=True);n=len(q)
        a=read(f'output/return_v1/evaluation/{panel}_STOCK_JEPA_daily.parquet')
        b=read(f'output/return_v1/evaluation/{panel}_linear_Ridge_daily.parquet')
        pair=a.merge(b,on='decision_date',suffixes=('_D','_L'),validate='one_to_one')
        pair=pair.merge(q[['decision_date']],on='decision_date',validate='one_to_one').sort_values('decision_date')
        assert len(pair)==n and (pair.stocks_D==pair.stocks_L).all()
        starts=rng.integers(0,n,size=(5000,int(np.ceil(n/63))))
        indices=((starts[:,:,None]+np.arange(63))%n).reshape(5000,-1)[:,:n]
        result={'period':panel,'dates':n,'forecast_metrics':{},'orthogonalization':{}}
        for metric in ['IC','RankIC','MSE','MAE']:
            x=pair[metric+'_D']-pair[metric+'_L']
            result['forecast_metrics'][metric]={'deep_mean':float(pair[metric+'_D'].mean()),
                'linear_mean':float(pair[metric+'_L'].mean()),'deep_minus_linear':stats(x,indices)}
        for col in q.columns:
            if col not in ['decision_date','year','stocks']:
                result['orthogonalization'][col]=stats(q[col],indices)
        periods.append(result)
    for rel,digest in SOURCES.items():
        assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==digest,rel
    result={'analysis_type':'Post-hoc analysis of already-observed, frozen annual walk-forward forecasts',
            'baseline':'Existing current-day 40-feature Ridge; not a full-history linear control',
            'orthogonalization_controls':'Current-date intercept and linear forecast only; not all original features',
            'known_universe_score':'Forecast-only projection fitted on full decision-day inference universe; future validity used only for scoring',
            'partial_correlation_sample':'Diagnostic on common observable endpoints, matching existing evaluation; not a directly exported trading signal',
            'partial_IC':'Correlation after residualizing both forecast and outcome against current-date linear forecast',
            'rank_partial_IC':'Residualize cross-sectional ranks first; not Spearman correlation of already-residualized raw values',
            'inference':'Approximate HAC and paired date-block bootstrap; no model-search or multiple-testing correction',
            'seed':SEED,'bootstrap_draws':5000,'bootstrap_block_sessions':63,
            'original_forecasts_models_or_trades_changed':False,'new_models_fitted':False,
            'sources_sha256':SOURCES,'periods':periods}
    (DEST/'diagnostics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),'utf-8')
    for p in periods:
        print(json.dumps({'period':p['period'],'dates':p['dates'],
            'IC_difference':p['forecast_metrics']['IC']['deep_minus_linear'],
            'RankIC_difference':p['forecast_metrics']['RankIC']['deep_minus_linear'],
            'partial_IC':p['orthogonalization']['level_partial_IC'],
            'partial_rank_IC':p['orthogonalization']['rank_partial_IC']},indent=2))

if __name__=='__main__':main()
