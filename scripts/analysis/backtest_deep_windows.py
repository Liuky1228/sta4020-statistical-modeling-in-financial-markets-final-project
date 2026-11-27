"""Compare rolling deep histories under the unchanged production GARCH-X policy."""
import os,sys,argparse,shutil
from pathlib import Path
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[name]='4'
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np
import pandas as pd
from preprocessing.core import sha256,write_json
from portfolio_model import core,backtest,ledger,optimizer,scenarios
OUT=ROOT/'output/deep_window_comparison_20261110'
BASE=ROOT/'output/portfolio_v1'

class SharedRisks(scenarios.Risks):
    def __init__(self,data):
        self.d=data;self.folder=OUT/'scratch_shared_risk_cache';self.folder.mkdir(parents=True,exist_ok=True)
        self.reused=0;self.generated=0;self.reused_linear=0
    def get(self,t):
        filename=f'{self.d.cal[t].date()}.npz';result=None
        for source in [BASE/'risk_cache',ROOT/'output/linear_signal_comparison_20261110/scratch_shared_risk_cache']:
            p=source/filename;meta=p.with_suffix('.json')
            if p.exists() and meta.exists():
                m=core.read(meta)
                assert m['config_sha256']==sha256(core.CONFIG)
                assert m['universe_policy']=='all_previously_quoted_codes'
                with np.load(p) as z:result={k:z[k] for k in z.files}
                self.reused+=1;self.reused_linear+=int(source!=BASE/'risk_cache');break
        if result is None:result=super().get(t);self.generated+=1
        eligible=self.d.eligible(t)[result['idx']]
        assert np.allclose(result['reference_weight'],eligible/max(eligible.sum(),1),atol=1e-10)
        assert int(result['history_end'])==t
        return result

def copy_expanding():
    folder=OUT/'portfolios/Expanding';folder.mkdir(parents=True,exist_ok=True);supplements=[]
    for phase in ['development','test']:
        source=BASE/f'backtests/{phase}/GARCH_X_lambda2';target=folder/f'backtests/{phase}/GARCH_X_lambda2'
        target.mkdir(parents=True,exist_ok=True)
        for p in source.iterdir():
            if p.is_file():
                q=target/p.name
                if q.exists():assert sha256(q)==sha256(p)
                else:shutil.copy2(p,q)
        if not (target/'holdings.parquet').exists():
            verified=ROOT/f'output/linear_signal_comparison_20261110/portfolios/STOCK_JEPA/backtests/{phase}/GARCH_X_lambda2'
            assert pd.read_parquet(source/'nav.parquet').equals(pd.read_parquet(verified/'nav.parquet'))
            assert pd.read_parquet(source/'trades.parquet').equals(pd.read_parquet(verified/'trades.parquet'))
            shutil.copy2(verified/'holdings.parquet',target/'holdings.parquet')
            supplements.append({'phase':phase,'holdings_source':(verified/'holdings.parquet').relative_to(ROOT).as_posix(),
                'NAV_and_trades_exactly_equal_original':True,'sha256':sha256(verified/'holdings.parquet')})
    for name in ['alpha_calibration.json','locked_selection.json']:
        p=BASE/name;q=folder/name
        if q.exists():assert sha256(q)==sha256(p)
        else:shutil.copy2(p,q)
    old=folder/'baseline_provenance.json'
    if old.exists() and not supplements:supplements=core.read(old).get('supplemental_reproduced_holdings',[])
    write_json(folder/'baseline_provenance.json',{'original_NAV_trades_and_metrics_copied_unchanged':True,'source':BASE.relative_to(ROOT).as_posix(),
        'supplemental_reproduced_holdings':supplements,
        'reason':'Existing executed portfolios already reproduced exactly in the history-linear experiment.',
        'reproduction':[core.read(ROOT/f'output/linear_signal_comparison_20261110/portfolios/STOCK_JEPA/deep_reproduction_{p}.json') for p in ['development','test']]})

def run(model):
    returns=OUT/'returns'/model;assert core.read(returns/'return_complete.json')['complete']
    folder=OUT/'portfolios'/model;folder.mkdir(parents=True,exist_ok=True)
    for module in [core,backtest,ledger,optimizer]:module.OUT=folder
    data=core.Inputs();original_support=np.isfinite(data.mu);mu=np.full_like(data.mu,np.nan);provenance=[]
    for year in range(2018,2027):
        p=returns/f'signals/signals_{year}.parquet';f=pd.read_parquet(p)
        assert not set(f.columns)&{'S3_label_valid','return_21_simple','target_end_date'}
        assert f.model_fit_cutoff.lt(f.decision_date).all() and f.latest_training_label_end.le(f.model_fit_cutoff).all()
        t=data.cal.get_indexer(f.decision_date);i=f.symbol.map(data.ids).to_numpy()
        assert (t>=0).all() and np.isfinite(f.predicted_return_21_simple).all()
        mu[t,i]=f.predicted_return_21_simple.to_numpy('float32')
        provenance.append({'path':p.relative_to(ROOT).as_posix(),'sha256':sha256(p),'rows':len(f)})
    assert np.array_equal(np.isfinite(mu),original_support),'Candidate universe changed with training history'
    data.mu=mu;data.provenance=provenance
    spec={'model':model,'signals':provenance,'portfolio_config_sha256':sha256(core.CONFIG),
        'implementation_sha256':backtest.implementation_hash(),'return_model_lock':core.read(returns/'protocol_locked.json'),
        'risk_model':'GARCH_X','risk_aversion':2.,'dynamic_rule':'unchanged production rule; endogenous trigger dates may differ',
        'alpha_calibration':'same rule independently fitted on complete 2018-2019 development labels only'}
    p=folder/'signal_run_spec.json'
    if p.exists():assert core.read(p)==spec
    else:write_json(p,spec)
    calibration=core.calibrate_alpha(data);risks=SharedRisks(data);results={}
    if model=='Rolling8':assert abs(calibration['slope']-core.read(BASE/'alpha_calibration.json')['slope'])<1e-12
    for phase in ['development','test']:
        results[phase]=backtest.run_backtest(data,risks,phase,'GARCH_X',2.,calibration['slope'],save_details=True)
        old=pd.read_parquet(BASE/f'backtests/{phase}/GARCH_X_lambda2/nav.parquet')
        new=pd.read_parquet(folder/f'backtests/{phase}/GARCH_X_lambda2/nav.parquet')
        assert old.date.equals(new.date)
        if model=='Rolling8':
            a=old if phase=='development' else old[old.date.dt.year.eq(2020)]
            b=new if phase=='development' else new[new.date.dt.year.eq(2020)]
            error=float(np.max(abs(a.nav.to_numpy()-b.nav.to_numpy())))
            assert error<2e-6,('Same-history portfolio reproduction failed',phase,error)
            write_json(folder/f'identical_history_reproduction_{phase}.json',{'passed':True,'max_NAV_difference':error,
                'period':'2018-2019' if phase=='development' else '2020','same_signals_and_initial_account':True})
    write_json(folder/'risk_cache_provenance.json',{'original_or_verified_linear_cache_loads':risks.reused,
        'verified_linear_cache_loads':risks.reused_linear,'own_cache_loads_or_builds':risks.generated,
        'same_reference_weights_asserted':True,'original_risk_parameters_unchanged':True,'risk_scenario_paths_excluded_from_archive':True})
    write_json(folder/'backtest_complete.json',{'complete':True,'model':model,'alpha_calibration':calibration,'results':results})

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--models',nargs='+',choices=['Rolling8','Rolling5'],default=['Rolling8','Rolling5']);args=ap.parse_args()
    snapshot=core.read(OUT/'original_input_manifest.json');copy_expanding()
    for model in args.models:run(model)
    for r in snapshot['files']:assert sha256(ROOT/r['path'])==r['sha256'],r['path']
    write_json(OUT/('backtest_completion_'+'_'.join(args.models)+'.json'),{'complete':True,'models':args.models,
        'original_files_unchanged':len(snapshot['files']),'chronological_training_isolated':True,'untouched_research_holdout':False})
    print('Fixed-GARCH-X rolling-history backtests complete',args.models,flush=True)
if __name__=='__main__':main()
