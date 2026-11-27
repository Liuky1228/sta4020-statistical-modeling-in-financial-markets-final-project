"""Pooled industry GARCH-X with analytic reverse-mode gradient and missing observations."""
import time,zipfile
import numpy as np
import pandas as pd
from numba import njit,prange,set_num_threads
from scipy.optimize import minimize
from .common import *

@njit(cache=True,parallel=True)
def likelihood_gradient(param,y,x,gid,reset,weight,G,D,pmax):
    N,T=y.shape;P=3*G+D
    gradients=np.zeros((N,P));values=np.zeros(N)
    a=param[:G];pp=pmax/(1+np.exp(-param[G:2*G]));qq=1/(1+np.exp(-param[2*G:3*G]))
    alpha=pp*qq;beta=pp*(1-qq)
    for i in prange(N):
        h=np.empty(T);tau=np.empty(T);active=np.empty(T,np.bool_)
        for t in range(T):
            g=gid[i,t];eta=a[g]
            for k in range(D):eta+=x[i,t,k]*param[3*G+k]
            active[t]=(-12<eta<12);tau[t]=np.exp(min(12.,max(-12.,eta)))
            if t==0 or reset[i,t]:h[t]=tau[t]
            else:
                if np.isfinite(y[i,t-1]):h[t]=(1-pp[g])*tau[t]+alpha[g]*y[i,t-1]**2+beta[g]*h[t-1]
                else:h[t]=(1-pp[g])*tau[t]+pp[g]*h[t-1]
            if weight[i,t]>0:values[i]+=.5*weight[i,t]*(np.log(h[t])+y[i,t]**2/h[t])
        adj=0.
        for t in range(T-1,-1,-1):
            g=gid[i,t]
            if weight[i,t]>0:adj+=.5*weight[i,t]*(1/h[t]-y[i,t]**2/(h[t]*h[t]))
            initial=t==0 or reset[i,t]
            eta_grad=adj*tau[t]*(1. if initial else (1-pp[g])) if active[t] else 0.
            gradients[i,g]+=eta_grad
            for k in range(D):gradients[i,3*G+k]+=eta_grad*x[i,t,k]
            if initial:adj=0.
            else:
                observed=np.isfinite(y[i,t-1]);prev=y[i,t-1]**2 if observed else h[t-1]
                da=adj*(prev-tau[t]);db=adj*(h[t-1]-tau[t])
                gradients[i,G+g]+=(da*qq[g]+db*(1-qq[g]))*pp[g]*(1-pp[g]/pmax)
                gradients[i,2*G+g]+=(da-db)*pp[g]*qq[g]*(1-qq[g])
                adj*=beta[g] if observed else pp[g]
    return values.sum(),gradients.sum(axis=0)

@njit(cache=True,parallel=True)
def filter_variance(param,y,x,gid,reset,G,D,pmax):
    N,T=y.shape;out=np.empty((N,T),np.float64)
    pp=pmax/(1+np.exp(-param[G:2*G]));qq=1/(1+np.exp(-param[2*G:3*G]))
    for i in prange(N):
        for t in range(T):
            g=gid[i,t];eta=param[g]
            for k in range(D):eta+=x[i,t,k]*param[3*G+k]
            tau=np.exp(min(12.,max(-12.,eta)))
            if t==0 or reset[i,t]:out[i,t]=tau
            elif np.isfinite(y[i,t-1]):out[i,t]=(1-pp[g])*tau+pp[g]*qq[g]*y[i,t-1]**2+pp[g]*(1-qq[g])*out[i,t-1]
            else:out[i,t]=(1-pp[g])*tau+pp[g]*out[i,t-1]
    return out

def parameter_values(param,G):
    p=cfg()['persistence_upper_bound']/(1+np.exp(-param[G:2*G]));q=1/(1+np.exp(-param[2*G:3*G]))
    return p*q,p*(1-q)

def feature_transform(start,end,record,centers=None,within_scale=None,company=True):
    """Outcome date s uses company features and industry at s-1, including next date T."""
    cal,symbols=metadata();T,N=len(cal),len(symbols);z=array('company_features6');ind=array('industry_id')
    dates=np.arange(start,end+1);predictors=np.maximum(dates-1,0)
    g=np.asarray(ind[predictors],np.int16);G=len(industries())
    if not company:return np.empty((N,len(dates),0),np.float32),g.T.copy(),None,None
    scaler=read(DATA/f'scalers/risk_{record["fit_id"]}.json')['X6']
    raw=np.asarray(z[predictors],np.float32);missing=~np.isfinite(raw)
    norm=(raw-np.asarray(scaler['mean'],np.float32))/np.asarray(scaler['std'],np.float32)
    cutoff=cal.searchsorted(pd.Timestamp(record['fit_cutoff']));first=cal.searchsorted(pd.Timestamp(record['first_outcome_date']))
    if centers is None:
        r=array('log_return_one_day');member=array('membership');fit=(dates>=first)&(dates<=cutoff)&(dates<T)
        ti=dates[fit];valid=member[ti-1]&np.isfinite(r[ti]);gg=g[fit]
        centers=np.zeros((G,6));within_scale=np.ones((G,6))
        for k in range(6):
            v=norm[fit,:,k];ok=valid&np.isfinite(v);counts=np.bincount(gg[ok],minlength=G)
            centers[:,k]=np.divide(np.bincount(gg[ok],weights=v[ok],minlength=G),counts,out=np.zeros(G),where=counts>0)
            ss=np.bincount(gg[ok],weights=(v[ok]-centers[gg[ok],k])**2,minlength=G)
            within_scale[:,k]=np.maximum(np.sqrt(np.divide(ss,counts,out=np.ones(G),where=counts>0)),.1)
    norm=np.clip((norm-centers[g])/within_scale[g],-cfg()['standardized_feature_clip'],cfg()['standardized_feature_clip'])
    norm=np.where(missing,0,norm).astype(np.float32)
    codes=industries();finance=np.isin(g,[codes.index(s) for s in ('40','41','43')])
    x=np.concatenate([norm,missing.astype(np.float32),(norm[:,:,1]*finance)[:,:,None]],axis=2)
    return x.transpose(1,0,2).copy(),g.T.copy(),centers,within_scale

def prepare(record,company=True,through=None,centers=None,within_scale=None):
    cal,symbols=metadata();T,N=len(cal),len(symbols)
    first=cal.searchsorted(pd.Timestamp(record['first_outcome_date']));cut=cal.searchsorted(pd.Timestamp(record['fit_cutoff']))
    start=max(1,first-cfg()['filter_burn_in']);end=cut if through is None else through
    x,g,centers,within_scale=feature_transform(start,end,record,centers,within_scale,company)
    y=np.full((N,end-start+1),np.nan)
    available=np.arange(start,min(end,T-1)+1)
    y[:,:len(available)]=np.asarray(array('log_return_one_day')[available]).T*cfg()['return_scale_for_fit']
    listed=array('listed');current=np.asarray(listed[np.minimum(np.arange(start,end+1),T-1)])
    prev=np.asarray(listed[np.arange(start-1,end)])
    reset=(~current|~prev).T.copy()
    mask=np.zeros(y.shape,bool);rel=np.flatnonzero((np.arange(start,end+1)>=first)&(np.arange(start,end+1)<=cut))
    mask[:,rel]=np.asarray(array('membership')[np.arange(start,end+1)[rel]-1]).T&np.isfinite(y[:,rel])
    counts=mask.sum(axis=0);days=max(int((counts>0).sum()),1)
    weight=mask/np.maximum(counts,1)[None,:]/days
    return {'x':x,'g':g,'y':y,'reset':reset,'weight':weight,'mask':mask,'start':start,'end':end,'first':first,'cut':cut,
      'centers':centers,'within_scale':within_scale}

def objective_function(d,penalty):
    G=len(industries());D=d['x'].shape[2];c=cfg()
    pooled=float(np.log(np.mean(d['y'][d['mask']]**2)))
    def objective(p):
        loss,gradient=likelihood_gradient(p,d['y'],d['x'],d['g'],d['reset'],d['weight'],G,D,c['persistence_upper_bound'])
        delta=p[:G]-pooled;lam=c['industry_intercept_penalty'];loss+=.5*lam*np.mean(delta*delta);gradient[:G]+=lam*delta/G
        if D:
            b=p[3*G:];loss+=.5*penalty*np.sum(b*b);gradient[3*G:]+=penalty*b
        a,b=parameter_values(p,G);da=a-a.mean();db=b-b.mean();lam=c['dynamics_shrinkage_penalty']
        loss+=.5*lam*np.mean(da*da+db*db)
        pp=a+b;q=np.divide(a,pp);ga=lam*da/G;gb=lam*db/G
        gradient[G:2*G]+=(ga*q+gb*(1-q))*pp*(1-pp/c['persistence_upper_bound'])
        gradient[2*G:3*G]+=(ga-gb)*pp*q*(1-q)
        return float(loss),gradient
    return objective,pooled

def fit_one(record,penalty,company=True):
    set_num_threads(cfg()['worker_threads']);name=tag(penalty) if company else 'GARCH'
    folder=OUT/f'marginal/{name}';folder.mkdir(parents=True,exist_ok=True);dest=folder/f'{record["fit_id"]}.npz'
    if dest.exists() and dest.with_suffix('.json').exists():
        m=read(dest.with_suffix('.json'))
        if m['config_sha256']!=sha256(CONFIG):raise ValueError('Risk model config mismatch')
        return
    d=prepare(record,company);G=len(industries());D=d['x'].shape[2];objective,pooled=objective_function(d,penalty)
    p=np.zeros(3*G+D);p[:G]=pooled
    persistence=.96;p[G:2*G]=np.log((persistence/cfg()['persistence_upper_bound'])/(1-persistence/cfg()['persistence_upper_bound']))
    q=.06/persistence;p[2*G:3*G]=np.log(q/(1-q))
    bounds=[(-6,6)]*G+[(-6,7)]*G+[(-8,4)]*G+[(-1,1)]*D
    started=time.monotonic();calls=[0]
    def cb(current):
        calls[0]+=1
        if calls[0]%25==0:log(f'{name} {record["fit_id"]}: iteration {calls[0]}')
    result=minimize(objective,p,jac=True,method='L-BFGS-B',bounds=bounds,callback=cb,
      options={'maxiter':cfg()['optimizer_maxiter'],'gtol':cfg()['optimizer_gtol'],'ftol':cfg()['optimizer_ftol'],'maxls':30})
    value,gradient=objective(result.x);alpha,beta=parameter_values(result.x,G)
    if not np.isfinite(value) or not np.isfinite(result.x).all():raise FloatingPointError('Invalid GARCH optimization')
    np.savez(dest,parameters=result.x,centers=d['centers'] if company else np.empty((0,0)),
      within_scale=d['within_scale'] if company else np.empty((0,0)))
    write_json(dest.with_suffix('.json'),{'fit':record,'model':name,'company_features':company,'penalty':penalty,
      'objective':value,'converged':bool(result.success),'optimizer_message':str(result.message),'iterations':int(result.nit),
      'gradient_inf':float(abs(gradient).max()),'seconds':time.monotonic()-started,'observations':int(d['mask'].sum()),
      'alpha':alpha.tolist(),'beta':beta.tolist(),'industry_order':industries(),
      'company_coefficient_order':['log_mcap','debt_to_assets','roe_ttm','ocf_to_avg_assets_ttm','asset_growth_yoy','quarterly_roa_std8']+
       ['missing_'+s for s in ['log_mcap','debt_to_assets','roe_ttm','ocf_to_avg_assets_ttm','asset_growth_yoy','quarterly_roa_std8']]+['financial_leverage_interaction'] if company else [],
      'company_coefficients':result.x[3*G:].tolist(),'config_sha256':sha256(CONFIG),
      'mean_model':'zero daily log mean; return forecasts never used','gap_policy':cfg()['gap_policy']})
    log(f'{name} {record["fit_id"]} fitted: converged={result.success}, seconds={time.monotonic()-started:.1f}, QMLE={value:.5f}')

def filter_one(record,penalty,company=True):
    cal,symbols=metadata();T=len(cal);name=tag(penalty) if company else 'GARCH';folder=OUT/f'filtered/{name}';folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'{record["fit_id"]}.npz'
    if path.exists():
        try:
            with np.load(path) as cached:
                if {'h','u','tau','start','first_effective','last_effective'}.issubset(cached.files):return
        except (EOFError,ValueError,OSError,zipfile.BadZipFile):
            log(f'Rebuilding incomplete filtered cache: {path.name}')
    records=fits();j=next(i for i,a in enumerate(records) if a['fit_id']==record['fit_id'])
    first=cal.searchsorted(pd.Timestamp(record['first_effective_date']))
    last=cal.searchsorted(pd.Timestamp(records[j+1]['first_effective_date']))-1 if j+1<len(records) else T-1
    fit=np.load(OUT/f'marginal/{name}/{record["fit_id"]}.npz')
    d=prepare(record,company,through=last+1,centers=fit['centers'] if company else None,within_scale=fit['within_scale'] if company else None)
    G=len(industries());D=d['x'].shape[2]
    h=filter_variance(fit['parameters'],d['y'],d['x'],d['g'],d['reset'],G,D,cfg()['persistence_upper_bound'])
    u=d['y']/np.sqrt(h)
    eta=fit['parameters'][:G][d['g']].astype(np.float64)
    if D:eta+=np.einsum('ntk,k->nt',d['x'],fit['parameters'][3*G:])
    tau=np.exp(np.clip(eta,-12,12))/10000
    temporary=path.with_suffix('.temporary.npz')
    np.savez_compressed(temporary,h=(h/10000).astype(np.float32),u=u.astype(np.float32),tau=tau.astype(np.float32),
      start=d['start'],first_effective=first,last_effective=last)
    temporary.replace(path)
    log(f'filtered {name} {record["fit_id"]} through {cal[last].date()}, with next-day forecast')

def daily_scores(name,record):
    a=np.load(OUT/f'filtered/{name}/{record["fit_id"]}.npz');cal,_=metadata();start=int(a['start']);first=int(a['first_effective']);last=int(a['last_effective'])
    variance=a['h']
    r=array('log_return_one_day');member=array('membership');listed=array('listed');rows=[]
    for t in range(first,last+1):
        valid=member[t-1]&listed[t-1]&np.isfinite(r[t]);h=variance[:,t-start][valid].astype(float);y=r[t,valid].astype(float)
        if len(h):rows.append({'date':cal[t],'QLIKE':float(np.mean(np.log(h)+y*y/h)),'mean_h':float(h.mean()),'mean_return_square':float((y*y).mean()),'stocks':len(h)})
    return pd.DataFrame(rows)

def run_marginals():
    records=fits();dev=[a for a in records if int(a['fit_id'][:4]) in cfg()['validation_years']]
    for r in dev:
        for penalty in cfg()['company_regularization_candidates']:fit_one(r,penalty);filter_one(r,penalty)
        fit_one(r,0,False);filter_one(r,0,False)
    scores={}
    for penalty in cfg()['company_regularization_candidates']:
        frames=[daily_scores(tag(penalty),r) for r in dev];score=pd.concat(frames,ignore_index=True)
        write_frame(OUT/f'validation/{tag(penalty)}_daily_QLIKE.parquet',score);scores[str(penalty)]=float(score.QLIKE.mean())
    best=min(scores,key=scores.get);lock={'company_penalty':float(best),'validation_daily_QLIKE':scores,'validation_years':[2018,2019],
      'risk_model_selected_using_return_forecasts':False,'config_sha256':sha256(CONFIG)}
    existing=OUT/'marginal_selection.json'
    if existing.exists() and read(existing)!=lock:raise ValueError('Marginal selection changed on resume')
    write_json(existing,lock)
    for r in records:
        fit_one(r,float(best));filter_one(r,float(best));fit_one(r,0,False);filter_one(r,0,False)
    for name in (tag(float(best)),'GARCH'):
        daily=pd.concat([daily_scores(name,r) for r in records],ignore_index=True)
        write_frame(OUT/f'evaluation/{name}_daily_QLIKE.parquet',daily)
    write_json(OUT/'marginal_complete.json',{'complete':True,'selected_model':tag(float(best)),'fit_count_each_model':len(records),'selection':lock})
