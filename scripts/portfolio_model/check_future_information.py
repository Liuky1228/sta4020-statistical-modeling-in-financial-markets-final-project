"""Integration check: alter future forecasts and filtered states without touching source files."""
import numpy as np
from .core import *
from .scenarios import Risks
from .optimizer import solve

def run_check():
    data=Inputs();t=int(data.cal.searchsorted(pd.Timestamp('2020-01-02')));original=Risks(data);base=original.get(t)
    record=fit_for_date(t);states={}
    for model in cfg()['risk_models']:
        state=original.state(record['fit_id'],model);changed={k:(v.copy() if isinstance(v,np.ndarray) else v) for k,v in state.items()}
        boundary=t+2-state['start'];changed['h'][:,boundary:]*=100;changed['tau'][:,boundary:]*=50
        if 'u' in changed:changed['u'][:,t+1-state['start']:]*=-100
        states[model]=changed
    data.mu[t+1:]=100*data.mu[t+1:]+10
    alternate=Risks(data);alternate.folder=ROOT/'tmp/portfolio_future_information';alternate.folder.mkdir(parents=True,exist_ok=True)
    alternate.state=lambda fit_id,model:states[model]
    # Each run gets a fresh derived cache, not the unmodified production cache.
    path=alternate.folder/f'{data.cal[t].date()}.json'
    if path.exists():path.write_text('{}','utf-8')
    after=alternate.get(t);checks=[]
    for model in cfg()['risk_models']:
        checks.append({'check':model+'_scenario_prefix_invariance','pass':bool(np.array_equal(base[model],after[model]))})
    lock=read(OUT/'locked_selection.json');slope=read(OUT/'alpha_calibration.json')['slope']
    for model in ('GARCH','GJR_X'):
        w0,_=solve(data,t,base,np.zeros(data.N),np.zeros(data.N,bool),model,lock['common_risk_aversion'],slope)
        w1,_=solve(data,t,after,np.zeros(data.N),np.zeros(data.N,bool),model,lock['common_risk_aversion'],slope)
        checks.append({'check':model+'_allocation_invariance','pass':bool(np.allclose(w0,w1,atol=1e-8))})
    result={'checks':len(checks),'passed':sum(a['pass'] for a in checks),'decision_date':str(data.cal[t].date()),
      'altered':'post-decision return forecasts; innovations after t; h/tau beyond the known next-day forecast',
      'original_source_files_modified':False,'results':checks}
    write_json(OUT/'future_information_audit.json',result)
    if result['checks']!=result['passed']:raise AssertionError('Future information altered an earlier decision')
    return result

if __name__=='__main__':print(run_check())
