"""Pooled GJR with analytic gradient and industry negative second-moment normalization."""
import time
import numpy as np
import pandas as pd
from numba import njit,prange,set_num_threads
from scipy.optimize import minimize
from preprocessing.core import ROOT,array,metadata,write_json,write_frame,sha256
from risk_model.common import read,fits,industries,log
from risk_model.marginal import prepare
OUT=ROOT/'output/portfolio_v1/gjr';CONFIG=ROOT/'config/portfolio_gjr_v1.json'
def config():return read(CONFIG)

@njit(cache=True,parallel=True)
def calculate(param,y,x,gid,reset,weight,kappa,G,D,gradient=True):
    N,T=y.shape;P=4*G+D;gr=np.zeros((N,P));loss=np.zeros(N);out=np.empty((N,T));targets=np.empty((N,T))
    p=.995/(1+np.exp(-param[G:2*G]));ea=np.exp(param[2*G:3*G]);ec=np.exp(param[3*G:4*G]);den=1+ea+ec
    wa=ea/den;wc=ec/den;wb=1/den
    for i in prange(N):
        active=np.empty(T,np.bool_)
        for t in range(T):
            g=gid[i,t];eta=param[g]
            for k in range(D):eta+=x[i,t,k]*param[4*G+k]
            active[t]=(-12<eta<12);tau=np.exp(min(12.,max(-12.,eta)));targets[i,t]=tau
            if t==0 or reset[i,t]:h=tau
            elif np.isfinite(y[i,t-1]):
                q=y[i,t-1]**2;negative=q/kappa[g] if y[i,t-1]<0 else 0.
                h=(1-p[g])*tau+p[g]*(wa[g]*q+wc[g]*negative+wb[g]*out[i,t-1])
            else:h=(1-p[g])*tau+p[g]*out[i,t-1]
            out[i,t]=h
            if weight[i,t]>0:loss[i]+=.5*weight[i,t]*(np.log(h)+y[i,t]**2/h)
        if gradient:
            adj=0.
            for t in range(T-1,-1,-1):
                g=gid[i,t];h=out[i,t]
                if weight[i,t]>0:adj+=.5*weight[i,t]*(1/h-y[i,t]**2/(h*h))
                initial=t==0 or reset[i,t];de=adj*targets[i,t]*(1. if initial else 1-p[g]) if active[t] else 0.
                gr[i,g]+=de
                for k in range(D):gr[i,4*G+k]+=de*x[i,t,k]
                if initial:adj=0.;continue
                if np.isfinite(y[i,t-1]):
                    q=y[i,t-1]**2;negative=q/kappa[g] if y[i,t-1]<0 else 0.;mix=wa[g]*q+wc[g]*negative+wb[g]*out[i,t-1]
                    gr[i,G+g]+=adj*(mix-targets[i,t])*p[g]*(1-p[g]/.995)
                    gr[i,2*G+g]+=adj*p[g]*wa[g]*(q-mix)
                    gr[i,3*G+g]+=adj*p[g]*wc[g]*(negative-mix)
                    adj*=p[g]*wb[g]
                else:
                    gr[i,G+g]+=adj*(out[i,t-1]-targets[i,t])*p[g]*(1-p[g]/.995);adj*=p[g]
    return loss.sum(),gr.sum(axis=0),out,targets

def moments(record,d):
    path=ROOT/f'output/risk_v1/filtered/GARCH/{record["fit_id"]}.npz'
    with np.load(path) as a:u=a['u'];start=int(a['start'])
    dates=np.arange(d['first'],d['cut']+1);values=u[:,dates-start].T.astype(float)
    g=array('industry_id')[dates-1];member=array('membership')[dates-1];ok=member&np.isfinite(values)
    total=np.bincount(g[ok],weights=values[ok]**2,minlength=len(industries()))
    neg=np.bincount(g[ok],weights=values[ok]**2*(values[ok]<0),minlength=len(industries()))
    k=np.divide(neg,total,out=np.full(len(industries()),.5),where=total>0)
    return np.clip(k,.1,.9)

def name_of(company,penalty):return 'GJR_X_'+str(penalty).replace('.','p') if company else 'GJR'

def objective(d,kappa,penalty):
    G=len(industries());D=d['x'].shape[2];pooled=float(np.log(np.mean(d['y'][d['mask']]**2)));c=config()
    def fun(param):
        value,grad,_,_=calculate(param,d['y'],d['x'],d['g'],d['reset'],d['weight'],kappa,G,D)
        a=param[:G]-pooled;value+=.5*c['industry_intercept_penalty']*np.mean(a*a);grad[:G]+=c['industry_intercept_penalty']*a/G
        if D:value+=.5*penalty*np.sum(param[4*G:]**2);grad[4*G:]+=penalty*param[4*G:]
        # Shrink the raw group logits moderately; penalties vanish as data support variation.
        for lo in (G,2*G,3*G):
            diff=param[lo:lo+G]-param[lo:lo+G].mean();lam=c['dynamics_penalty']
            value+=.5*lam*np.mean(diff*diff);grad[lo:lo+G]+=lam*diff/G
        return float(value),grad
    return fun,pooled

def fit_one(record,company,penalty):
    set_num_threads(6);name=name_of(company,penalty);folder=OUT/name;folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'{record["fit_id"]}.npz';meta=path.with_suffix('.json')
    if path.exists() and meta.exists():
        if read(meta)['config_sha256']!=sha256(CONFIG):raise ValueError('GJR config changed')
        return
    d=prepare(record,company);kappa=moments(record,d);G=len(industries());D=d['x'].shape[2];fun,pooled=objective(d,kappa,penalty)
    p=np.zeros(4*G+D);p[:G]=pooled;p[G:2*G]=np.log(.96/(.995-.96));p[2*G:3*G]=np.log(.04/.90);p[3*G:4*G]=np.log(.02/.90)
    bounds=[(-6,6)]*G+[(-6,7)]*G+[(-9,3)]*(2*G)+[(-1,1)]*D;started=time.monotonic();c=config()
    result=minimize(fun,p,jac=True,method='L-BFGS-B',bounds=bounds,
      options={'maxiter':c['optimizer_maxiter'],'gtol':c['optimizer_gtol'],'ftol':c['optimizer_ftol'],'maxls':30})
    if not result.success:
        result=minimize(fun,result.x,jac=True,method='L-BFGS-B',bounds=bounds,
          options={'maxiter':c['optimizer_maxiter'],'gtol':c['optimizer_gtol'],'ftol':c['optimizer_ftol'],'maxls':50})
    value,grad=fun(result.x)
    if not np.isfinite(value):raise FloatingPointError('Invalid GJR fit')
    temporary=path.with_suffix('.temporary.npz');np.savez(temporary,parameters=result.x,kappa=kappa,
      centers=d['centers'] if company else np.empty((0,0)),within_scale=d['within_scale'] if company else np.empty((0,0)));temporary.replace(path)
    write_json(meta,{'fit':record,'company':company,'penalty':penalty,'converged':bool(result.success),'message':str(result.message),
      'objective':value,'gradient_inf':float(abs(grad).max()),'iterations':int(result.nit),'seconds':time.monotonic()-started,
      'config_sha256':sha256(CONFIG),'source_risk_config_sha256':sha256(ROOT/'config/risk_v1.json')})
    log(f'{name} {record["fit_id"]} converged={result.success} seconds={time.monotonic()-started:.1f}')

def filter_one(record,company,penalty):
    name=name_of(company,penalty);path=OUT/name/f'{record["fit_id"]}_states.npz'
    if path.exists():
        try:
            with np.load(path) as a:
                if 'h' in a.files and 'tau' in a.files:return
        except (ValueError,EOFError,OSError):pass
    cal,_=metadata();records=fits();j=next(k for k,a in enumerate(records) if a['fit_id']==record['fit_id'])
    first=cal.searchsorted(pd.Timestamp(record['first_effective_date']));last=cal.searchsorted(pd.Timestamp(records[j+1]['first_effective_date']))-1 if j+1<len(records) else len(cal)-1
    with np.load(OUT/name/f'{record["fit_id"]}.npz') as a:p=a['parameters'];kappa=a['kappa'];centers=a['centers'];scale=a['within_scale']
    d=prepare(record,company,through=last+1,centers=centers if company else None,within_scale=scale if company else None)
    _,_,h,tau=calculate(p,d['y'],d['x'],d['g'],d['reset'],d['weight'],kappa,len(industries()),d['x'].shape[2],False)
    G=len(industries());persistence=.995/(1+np.exp(-p[G:2*G]))
    temporary=path.with_suffix('.temporary.npz');np.savez_compressed(temporary,h=(h/10000).astype('float32'),tau=(tau/10000).astype('float32'),
      persistence=persistence,start=d['start'],first_effective=first,last_effective=last);temporary.replace(path)

def scores(record,company,penalty):
    cal,_=metadata();rows=[]
    with np.load(OUT/name_of(company,penalty)/f'{record["fit_id"]}_states.npz') as a:h=a['h'];start=int(a['start']);first=int(a['first_effective']);last=int(a['last_effective'])
    for t in range(first,last+1):
        r=array('log_return_one_day')[t];ok=array('membership')[t-1]&array('listed')[t-1]&np.isfinite(r)
        v=h[ok,t-start].astype(float);y=r[ok].astype(float)
        rows.append({'date':cal[t],'QLIKE':float(np.mean(np.log(v)+y*y/v)),'stocks':int(ok.sum())})
    return pd.DataFrame(rows)

def run():
    records=fits();dev=[r for r in records if int(r['fit_id'][:4])<2020];choices=config()['company_penalties']
    for r in dev:
        for penalty in choices:fit_one(r,True,penalty);filter_one(r,True,penalty)
        fit_one(r,False,0);filter_one(r,False,0)
    losses={}
    for penalty in choices:
        frame=pd.concat([scores(r,True,penalty) for r in dev],ignore_index=True);write_frame(OUT/f'validation_{penalty}.parquet',frame);losses[str(penalty)]=float(frame.QLIKE.mean())
    best=float(min(losses,key=losses.get));lock={'company_penalty':best,'validation_QLIKE':losses,'selection_years':[2018,2019],'config_sha256':sha256(CONFIG)}
    if (OUT/'selection.json').exists() and read(OUT/'selection.json')!=lock:raise ValueError('Selection changed')
    write_json(OUT/'selection.json',lock)
    for r in records:
        for company,penalty in [(False,0),(True,best)]:fit_one(r,company,penalty);filter_one(r,company,penalty)
    for company,penalty in [(False,0),(True,best)]:write_frame(OUT/f'{"GJR_X" if company else "GJR"}_daily_QLIKE.parquet',pd.concat([scores(r,company,penalty) for r in records],ignore_index=True))
    write_json(OUT/'complete.json',{'complete':True,'models':{'GJR':'GJR','GJR_X':name_of(True,best)},'selection':lock})

if __name__=='__main__':run()
