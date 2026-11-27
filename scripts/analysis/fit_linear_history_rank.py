"""Ranking-selected robustness control from development fits; same linear class."""
import sys,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts/analysis'))
from fit_linear_history import Experiment,OUT,CFG,read,log
from preprocessing.core import write_json,write_frame,sha256
import numpy as np
import pandas as pd

config=ROOT/'config/linear_history_rank_robustness_20261110.json'
parser=argparse.ArgumentParser();parser.add_argument('--lock-only',action='store_true');args=parser.parse_args()
lock=OUT/'ranking_selection.json'
if not lock.exists():
    mse_lock=read(OUT/'locked_selection.json');scores={}
    for p in mse_lock['development_equal_year_MSE']:
        penalty=float(p);a=[read(OUT/f'models/{year}/lambda_{penalty:g}/validation_metrics.json') for year in [2018,2019]]
        scores[p]=float(np.mean([r['RankIC']['mean'] for r in a]))
    chosen=float(max(scores,key=scores.get))
    write_json(lock,{'lambda':chosen,'development_equal_year_RankIC':scores,'config_sha256':sha256(config),
        'fit_config_sha256':sha256(CFG),'selection_uses_test_results':False,'selection_uses_portfolio_results':False,
        'reason':read(config)['reason'],'research_holdout_is_untouched':False})
log(f'RANKING LOCK {read(lock)}')
if args.lock_only:sys.exit(0)
e=Experiment();chosen=read(lock)['lambda']
for year in range(2018,2027):
    e.fit_year(year,[chosen]);folder=OUT/f'models/{year}/lambda_{chosen:g}'
    if (folder/'predictions.parquet').exists():frame=pd.read_parquet(folder/'predictions.parquet')
    else:frame,_=e.predict(year,chosen)
    write_frame(OUT/f'predictions_rank/predictions_{year}.parquet',frame)
    columns=['row_id','symbol','decision_date','execution_date','predicted_return_21_simple','model_fit_cutoff','latest_training_label_end']
    signal=frame[columns].copy();signal['forecast_horizon_sessions']=21;signal['execution_lag_sessions']=1
    write_frame(OUT/f'signals_rank/signals_{year}.parquet',signal)
log('Ranking-selected history linear complete')
