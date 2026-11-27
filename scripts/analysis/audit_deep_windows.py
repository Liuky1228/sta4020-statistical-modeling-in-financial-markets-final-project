"""Independent row-selection, execution, accounting and reporting checks."""
import sys,json,hashlib,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np
import pandas as pd
from preprocessing.core import metadata,array,sha256,write_json
from PIL import Image
OUT=ROOT/'output/deep_window_comparison_20261110'
def read(p):return json.loads(Path(p).read_text('utf-8'))

def main():
    assert read(OUT/'training_complete.json')['complete'];checks=[]
    def check(name,ok,detail=None):
        checks.append({'check':name,'passed':bool(ok),'detail':detail})
        assert ok,(name,detail)
    snapshot=read(OUT/'original_input_manifest.json')
    for r in snapshot['files']:check('original unchanged: '+r['path'],sha256(ROOT/r['path'])==r['sha256'])
    calendar,symbols=metadata();ids={s:i for i,s in enumerate(symbols)}
    cols=['row_id','decision_date','target_end_date','S2_label_valid','S3_label_valid']
    f=pd.concat([pd.read_parquet(p,columns=cols) for p in sorted((ROOT/'data/processed_v1/samples').glob('samples_*.parquet'))],ignore_index=True)
    removed=0
    for width in [8,5]:
        folder=OUT/f'returns/Rolling{width}'
        for year in range(2018,2027):
            w=read(folder/f'models/{year}/window_manifest.json');done=read(folder/f'models/{year}/fold_complete.json')
            scaler=read(folder/f'scalers/S2_{year}.json');coordinates=read(folder/f'models/{year}/P16_coordinates.json')
            check(f'Rolling{width} {year} scaler training selection',scaler['selection']['sorted_row_ids_sha256']==w['S2']['sorted_row_ids_sha256'])
            check(f'Rolling{width} {year} fixed S1 and scaler provenance',coordinates['raw_prior_manifest_sha256']==sha256(ROOT/'output/return_v1/priors/manifest.json') and not coordinates['historical_raw_priors_refitted'] and coordinates['feature_scaler_sha256']==sha256(folder/f'scalers/S2_{year}.json'))
            check(f'Rolling{width} {year} finite train-only normalization',np.isfinite(scaler['X']['mean']).all() and np.isfinite(scaler['X']['std']).all() and (np.asarray(scaler['X']['std'])>0).all())
            start=pd.Timestamp(max(2012,year-width),1,1);cut=pd.Timestamp(year,1,1)
            for stage in ['S2','S3']:
                chosen=f[f.decision_date.ge(start)&f.target_end_date.lt(cut)&f[stage+'_label_valid']]
                digest=hashlib.sha256(np.sort(chosen.row_id.to_numpy('int64')).tobytes()).hexdigest()
                check(f'Rolling{width} {year} {stage} exact selected rows',digest==w[stage]['sorted_row_ids_sha256'] and len(chosen)==w[stage]['count'])
                check(f'Rolling{width} {year} {stage} completed labels and start',chosen.target_end_date.lt(cut).all() and chosen.decision_date.ge(start).all())
            p=folder/f'signals/signals_{year}.parquet';signal=pd.read_parquet(p)
            original=pd.read_parquet(ROOT/f'output/return_v1/signals/signals_{year}.parquet')
            check(f'Rolling{width} {year} same inference support',signal.row_id.equals(original.row_id))
            check(f'Rolling{width} {year} outcome-free allocation',not set(signal)&{'return_21_simple','target_end_date','S3_label_valid','future_feature_fraction'})
            check(f'Rolling{width} {year} chronological provenance',signal.model_fit_cutoff.lt(signal.decision_date).all() and signal.latest_training_label_end.le(signal.model_fit_cutoff).all())
            check(f'Rolling{width} {year} unchanged completed predictions',sha256(folder/f'predictions/predictions_{year}.parquet')==done['prediction_sha256'])
            if width==8 and year<=2020:check(f'Rolling8 {year} exact forecast reproduction',signal.predicted_return_21_simple.equals(original.predicted_return_21_simple))
            removed+=done['scratch_bytes_removed']
        check(f'Rolling{width} scratch descriptors removed',not list((folder/'encoded').rglob('*.npy')))
    del f
    for model in ['Expanding','Rolling8','Rolling5']:
        folder=OUT/'portfolios'/model;cal=read(folder/'alpha_calibration.json');check(model+' calibration development only',not cal['test_labels_used'] and cal['label_end_at_or_before']=='2019-12-31')
        if model!='Expanding':
            for source in read(folder/'signal_run_spec.json')['signals']:check(model+' consumed signal unchanged: '+source['path'],sha256(ROOT/source['path'])==source['sha256'])
        for phase in ['development','test']:
            p=folder/f'backtests/{phase}/GARCH_X_lambda2';nav=pd.read_parquet(p/'nav.parquet');tr=pd.read_parquet(p/'trades.parquet');h=pd.read_parquet(p/'holdings.parquet');done=read(p/'complete.json')
            check(model+' '+phase+' fixed risk and config',done['spec']['variant']=='GARCH_X' and done['spec']['risk_aversion']==2 and done['spec']['config_sha256']==sha256(ROOT/'config/portfolio_v1.json'))
            prev=np.r_[1.,nav.nav.to_numpy()[:-1]]
            check(model+' '+phase+' NAV arithmetic',np.allclose(nav.nav/prev-1,nav.net_return,atol=1e-12,rtol=0))
            costs=tr.groupby('execution_date').fee.sum().reindex(nav.date,fill_value=0).to_numpy()/prev
            turnover=tr.groupby('execution_date').notional.sum().reindex(nav.date,fill_value=0).to_numpy()/prev
            check(model+' '+phase+' costs',np.allclose(costs,nav.cost_fraction,atol=1e-12,rtol=0))
            check(model+' '+phase+' common one-way fee',np.allclose(tr.fee,tr.notional*.001,atol=1e-12,rtol=0))
            check(model+' '+phase+' turnover',np.allclose(turnover,nav.turnover_fraction,atol=1e-12,rtol=0))
            equity=h.groupby('date').value.sum().reindex(nav.date,fill_value=0).to_numpy();unreported=nav.nav*(1-nav.cash_weight)-equity
            check(model+' '+phase+' sparse holdings reconciliation',unreported.ge(-1e-10).all() and unreported.le(len(symbols)*1e-8+1e-9).all(),{'max_unreported_tiny_value':float(unreported.max()),'bound_from_1e-8_reporting_threshold':len(symbols)*1e-8})
            ti=calendar.get_indexer(tr.execution_date);di=calendar.get_indexer(tr.decision_date);si=tr.symbol.map(ids).to_numpy()
            allowed=np.where(tr.side.eq('buy'),array('can_buy')[ti,si],array('can_sell')[ti,si])
            check(model+' '+phase+' executable and lagged trades',allowed.all() and (ti==di+1).all())
            check(model+' '+phase+' no leverage or short positions',nav.cash_weight.ge(-1e-10).all() and h.weight.ge(-1e-10).all())
            periods=[('development',nav.iloc[1:])] if phase=='development' else [('primary_OOS',nav[nav.date.dt.year.lt(2026)].iloc[1:]),('confirmation',nav[nav.date.dt.year.eq(2026)])]
            for name,a in periods:
                r=a.net_return.to_numpy();ex=r-a.rf_return.to_numpy();wealth=np.r_[1.,np.cumprod(1+r)]
                calculated=[wealth[-1]-1,wealth[-1]**(252/len(r))-1,r.std(ddof=1)*np.sqrt(252),ex.mean()/ex.std(ddof=1)*np.sqrt(252),(1-wealth/np.maximum.accumulate(wealth)).max()]
                check(model+' '+name+' independent performance',np.allclose(calculated,[done['metrics'][name][k] for k in ['total_return','annualized_return','annualized_volatility','Sharpe','maximum_drawdown']],atol=1e-12,rtol=0))
    catalog=read(OUT/'figure_catalog.json');panels=[p for f in catalog for p in f['panels']]
    for f in catalog+panels:
        svg=(OUT/f['svg']).read_text('utf-8');check('English and TNR: '+f['svg'],'Times New Roman' in svg and not re.search(r'[\u3400-\u9fff]',svg) and '<text' in svg)
        with Image.open(OUT/f['png']) as im:check('300 dpi: '+f['png'],min(im.info['dpi'])>=299)
    write_json(OUT/'validation.json',{'passed':True,'checks':checks,'original_source_files_unchanged':len(snapshot['files']),
        'combined_figures':len(catalog),'standalone_panels':len(panels),'new_fold_cache_bytes_removed':removed,
        'S1_frozen_expanding':True,'window_experiment_is_untouched_holdout':False,'one_seed_and_fixed_update_budget':True})
    print('All rolling-history checks passed',len(checks),flush=True)
if __name__=='__main__':main()
