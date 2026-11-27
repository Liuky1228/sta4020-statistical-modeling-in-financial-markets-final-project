"""Resolve a development-grid boundary before fitting any new OOS control."""
import sys,json,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
from fit_linear_history import Experiment,OUT,CFG,read,log
from preprocessing.core import write_json,sha256
import numpy as np

extension=ROOT/'config/linear_history_development_extension_20261110.json'
assert not (OUT/'models/2020').exists(),'Development extension must precede new OOS fitting'
prior=read(OUT/'locked_selection.json')
if not (OUT/'initial_grid_selection.json').exists():shutil.copy2(OUT/'locked_selection.json',OUT/'initial_grid_selection.json')
extra=read(extension)['additional_ridge_candidates'];scores=prior['development_year_MSE'].copy();e=Experiment()
for p in extra:scores[str(p)]=[]
for year in [2018,2019]:
    e.fit_year(year,extra)
    for p in extra:
        folder=OUT/f'models/{year}/lambda_{p:g}'
        if (folder/'predictions.parquet').exists() and (folder/'validation_metrics.json').exists():metrics=read(folder/'validation_metrics.json')
        else:_,metrics=e.predict(year,p)
        scores[str(p)].append(metrics['date_mean_MSE'])
means={k:float(np.mean(v)) for k,v in scores.items()};chosen=float(min(means,key=means.get))
write_json(OUT/'locked_selection.json',{'lambda':chosen,'development_equal_year_MSE':means,'development_year_MSE':scores,
    'selection_uses_test_results':False,'config_sha256':sha256(CFG),'development_extension_sha256':sha256(extension),
    'implementation_sha256':sha256(ROOT/'scripts/analysis/fit_linear_history.py'),
    'extension_performed_before_any_new_OOS_fit':True,'caveat':read(CFG)['selection_caveat']})
log(f'FINAL DEVELOPMENT LOCK lambda={chosen:g}, MSE={means}')
