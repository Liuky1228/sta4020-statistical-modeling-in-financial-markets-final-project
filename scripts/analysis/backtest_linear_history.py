"""Replace only return forecasts, reusing the production GARCH-X allocation engine."""
import os,sys,json,time,argparse
from pathlib import Path
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[name]='4'
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np
import pandas as pd
from preprocessing.core import sha256,write_json
from portfolio_model import core,backtest,ledger,optimizer,scenarios

OUT=ROOT/'output/linear_signal_comparison_20261110'
BASE=ROOT/'output/portfolio_v1'
LINEAR=ROOT/'output/return_linear_history_v1_20261110'

class SharedRisks(scenarios.Risks):
    def __init__(self,data):
        self.d=data;self.folder=OUT/'scratch_shared_risk_cache';self.folder.mkdir(parents=True,exist_ok=True)
        self.reused=0;self.generated=0
    def get(self,t):
        p=BASE/f'risk_cache/{self.d.cal[t].date()}.npz';meta=p.with_suffix('.json')
        if p.exists() and meta.exists():
            m=core.read(meta)
            assert m['config_sha256']==sha256(core.CONFIG)
            assert m['universe_policy']=='all_previously_quoted_codes'
            with np.load(p) as z:result={k:z[k] for k in z.files}
            self.reused+=1
        else:
            result=super().get(t);self.generated+=1
        eligible=self.d.eligible(t)[result['idx']]
        assert np.allclose(result['reference_weight'],eligible/max(eligible.sum(),1),atol=1e-10)
        assert int(result['history_end'])==t
        return result

def original_snapshot():
    p=OUT/'original_input_manifest.json'
    if p.exists():return core.read(p)
    paths=[ROOT/'config/portfolio_v1.json',ROOT/'config/return_v1.json',BASE/'locked_selection.json',BASE/'alpha_calibration.json',
           ROOT/'output/return_v1/locked_selection.json',ROOT/'output/risk_v1/marginal_complete.json',BASE/'gjr/selection.json',
           ROOT/'output/return_v1/priors/manifest.json',ROOT/'data/processed_v1/matrices/features40.npy',ROOT/'output/return_v1/priors/raw8.npy']
    for year in range(2018,2027):
        paths.extend([ROOT/f'output/return_v1/signals/signals_{year}.parquet',ROOT/f'output/return_v1/models/{year}/S2_epoch1.pt',ROOT/f'output/return_v1/models/{year}/S3_epoch2.pt'])
    for phase in ['development','test']:
        paths.extend((BASE/f'backtests/{phase}/GARCH_X_lambda2').glob('*'))
    for folder in ['scripts/portfolio_model','output/risk_v1/marginal']:
        paths.extend(p for p in (ROOT/folder).rglob('*') if p.is_file() and p.suffix in ['.json','.py'])
    result={'files':[{'path':p.relative_to(ROOT).as_posix(),'sha256':sha256(p),'bytes':p.stat().st_size} for p in sorted(set(paths)) if p.is_file()]}
    write_json(OUT/'original_input_manifest.json',result);return result

def run(model,phases):
    folder=OUT/'portfolios'/model;folder.mkdir(parents=True,exist_ok=True)
    # Imported modules keep independent OUT bindings. Risk parameters and legacy
    # scenario sources remain in their original directory; only result writers move.
    for module in [core,backtest,ledger,optimizer]:module.OUT=folder
    data=core.Inputs();original_finite=np.isfinite(data.mu)
    if model in ['LinearHistory','LinearHistoryRank']:
        mu=np.full_like(data.mu,np.nan);provenance=[]
        for p in sorted((LINEAR/('signals_rank' if model=='LinearHistoryRank' else 'signals')).glob('signals_*.parquet')):
            f=pd.read_parquet(p)
            assert not set(f.columns)&{'S3_label_valid','return_21_simple','target_end_date'}
            assert f.model_fit_cutoff.lt(f.decision_date).all()
            assert f.latest_training_label_end.le(f.model_fit_cutoff).all()
            t=data.cal.get_indexer(f.decision_date);i=f.symbol.map(data.ids).to_numpy()
            assert (t>=0).all() and np.isfinite(f.predicted_return_21_simple).all()
            mu[t,i]=f.predicted_return_21_simple.to_numpy('float32')
            provenance.append({'path':p.relative_to(ROOT).as_posix(),'sha256':sha256(p),'rows':len(f)})
        assert np.array_equal(np.isfinite(mu),original_finite),'Return-model candidate universes differ'
        data.mu=mu;data.provenance=provenance
    spec={'model':model,'signals':data.provenance,'portfolio_config_sha256':sha256(core.CONFIG),
          'implementation_sha256':backtest.implementation_hash(),'return_model_lock':core.read(LINEAR/('ranking_selection.json' if model=='LinearHistoryRank' else 'locked_selection.json')) if model!='STOCK_JEPA' else core.read(ROOT/'output/return_v1/locked_selection.json'),
          'risk_model':'GARCH_X','risk_aversion':2.,'dynamic_rule':'same production rule; endogenous trigger dates may differ'}
    p=folder/'signal_run_spec.json'
    if p.exists():assert core.read(p)==spec,'Signal or run configuration changed'
    else:write_json(p,spec)
    calibration=core.calibrate_alpha(data);slope=calibration['slope']
    if model=='STOCK_JEPA':assert abs(slope-core.read(BASE/'alpha_calibration.json')['slope'])<1e-12
    risks=SharedRisks(data);results={}
    for phase in phases:
        result=backtest.run_backtest(data,risks,phase,'GARCH_X',2.,slope,save_details=True);results[phase]=result
        if model=='STOCK_JEPA':
            old=pd.read_parquet(BASE/f'backtests/{phase}/GARCH_X_lambda2/nav.parquet')
            new=pd.read_parquet(folder/f'backtests/{phase}/GARCH_X_lambda2/nav.parquet')
            assert old.date.equals(new.date)
            error=float(np.max(np.abs(old.nav-new.nav)))
            assert error<2e-6,('Deep portfolio failed reproduction',phase,error)
            write_json(folder/f'deep_reproduction_{phase}.json',{'passed':True,'max_NAV_difference':error,'same_dates':True})
    write_json(folder/'risk_cache_provenance.json',{'original_cache_loads':risks.reused,'new_cache_loads_or_builds':risks.generated,
        'same_reference_weights_asserted':True,'original_risk_parameters_used':True,'new_caches_excluded_from_report_archive':True})
    return {'alpha_calibration':calibration,'results':results}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',choices=['all','STOCK_JEPA','LinearHistory','LinearHistoryRank'],default='all');ap.add_argument('--snapshot-only',action='store_true');args=ap.parse_args()
    OUT.mkdir(exist_ok=True);snapshot=original_snapshot()
    if args.snapshot_only:print('Original snapshot captured',len(snapshot['files']),flush=True);return
    lock=core.read(LINEAR/'locked_selection.json');assert not lock['selection_uses_test_results']
    models=['STOCK_JEPA','LinearHistory','LinearHistoryRank'] if args.model=='all' else [args.model]
    results={m:run(m,['development','test']) for m in models}
    for r in snapshot['files']:assert sha256(ROOT/r['path'])==r['sha256'],r['path']
    write_json(OUT/f'backtest_completion_{args.model}.json',{'models':results,'original_files_unchanged':len(snapshot['files']),
        'chronological_isolation':True,'untouched_research_holdout':False})
    print('Comparison backtest complete',models,flush=True)

if __name__=='__main__':main()
