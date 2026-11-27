"""Rebuild derived research data. Does not fit return/risk models or edit source data."""
import argparse
import json
from datetime import datetime,timezone
from preprocessing.core import ROOT,OUT,CONFIG_PATH,sha256,write_json,log

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stages',nargs='+',choices=['all','market','features','company','samples','splits','risk','validate'],default=['all'])
    args=parser.parse_args()
    order=['market','features','company','samples','splits','risk','validate']
    stages=order if 'all' in args.stages else [s for s in order if s in args.stages]
    from preprocessing.market import build_market
    from preprocessing.features import build_features
    from preprocessing.financial import build_company_features
    from preprocessing.samples import build_samples
    from preprocessing.splits import build_splits,build_risk_scalers
    from preprocessing.risk import build_risk_inputs
    from preprocessing.quality import check_outputs
    def splits():build_splits();build_risk_scalers()
    functions=dict(market=build_market,features=build_features,company=build_company_features,
      samples=build_samples,splits=splits,risk=build_risk_inputs,validate=check_outputs)
    for stage in stages:
        log(f'START {stage}');functions[stage]();log(f'FINISH {stage}')
    code=list((ROOT/'scripts/preprocessing').glob('*.py'))+[ROOT/'scripts/run_preprocessing.py']
    write_json(OUT/'run_manifest.json',{'completed_utc':datetime.now(timezone.utc).isoformat(),
      'stages_this_invocation':stages,'config_sha256':sha256(CONFIG_PATH),
      'code_sha256':{str(p.relative_to(ROOT)):sha256(p) for p in code},
      'pipeline_status':'validated' if 'validate' in stages else 'partial_stages_completed',
      'model_training':False,'strategy_backtest':False})

if __name__=='__main__':main()
