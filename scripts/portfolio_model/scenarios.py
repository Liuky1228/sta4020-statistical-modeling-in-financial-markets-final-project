"""Common filtered historical blocks; only the GARCH variance dynamics differ."""
import gc,time
from functools import lru_cache
import numpy as np
from .core import *

class Risks:
    def __init__(self,data):
        self.d=data;self.folder=OUT/'risk_cache';self.folder.mkdir(parents=True,exist_ok=True)
    @lru_cache(maxsize=8)
    def state(self,fit_id,model):
        if model in ('GARCH','GARCH_X'):
            name='GARCH' if model=='GARCH' else read(ROOT/'output/risk_v1/marginal_complete.json')['selected_model']
            with np.load(ROOT/f'output/risk_v1/filtered/{name}/{fit_id}.npz') as a:s={k:a[k] for k in ('h','tau','start')}
            p=read(ROOT/f'output/risk_v1/marginal/{name}/{fit_id}.json');s['persistence']=np.array(p['alpha'])+np.array(p['beta'])
            if model=='GARCH':
                with np.load(ROOT/f'output/risk_v1/filtered/GARCH/{fit_id}.npz') as a:s['u']=a['u']
        else:
            name='GJR' if model=='GJR' else 'GJR_X_'+str(read(OUT/'gjr/selection.json')['company_penalty']).replace('.','p')
            with np.load(OUT/f'gjr/{name}/{fit_id}_states.npz') as a:s={k:a[k] for k in ('h','tau','start','persistence')}
        s['start']=int(s['start']);return s
    def daily_h(self,t,model,idx):
        s=self.state(fit_for_date(t)['fit_id'],model);last=self.d.last_quote[t,idx]
        dates=np.where(self.d.a('listed')[t,idx],t+1,np.maximum(last,s['start']))
        return s['h'][idx,dates-s['start']].astype(float)
    def build(self,t):
        path=self.folder/f'{self.d.cal[t].date()}.npz';meta=path.with_suffix('.json')
        if path.exists() and meta.exists() and read(meta).get('universe_policy')=='all_previously_quoted_codes':
            if read(meta)['config_sha256']!=sha256(CONFIG):raise ValueError('Portfolio risk cache config mismatch')
            return
        started=time.monotonic()
        d=self.d;c=cfg();record=fit_for_date(t);baseline=self.state(record['fit_id'],'GARCH')
        idx=np.flatnonzero(d.last_quote[t]>=0)
        first=max(baseline['start'],t-c['innovation_history_sessions']+1);dates=np.arange(first,t+1)
        U=baseline['u'][:,dates-baseline['start']].T.astype(float);historic_g=d.a('industry_id')[dates-1];member=d.a('membership')[dates-1]
        current_g=d.a('industry_id')[t,idx].copy();last=d.last_quote[t,idx];lastsafe=np.maximum(last,0)
        proxy=~d.a('listed')[t,idx];current_g[proxy]=d.a('industry_id')[lastsafe[proxy],idx[proxy]]
        fallback=np.zeros((len(dates),len(industries())))
        market=np.zeros(len(dates))
        for k in range(len(dates)):
            good=member[k]&np.isfinite(U[k]);market[k]=float(np.median(U[k,good])) if good.any() else 0.
            for g in np.unique(current_g):
                valid=good&(historic_g[k]==g);fallback[k,g]=float(np.median(U[k,valid])) if valid.any() else market[k]
        values=U[:,idx];missing=~np.isfinite(values);values=np.where(missing,fallback[:,current_g],values)
        means=values.mean(0);sd=values.std(0,ddof=1);sd=np.maximum(sd,.1);values=(values-means)/sd
        # A shared constant-correlation target, estimated only from current eligible names.
        eligible=d.eligible(t)[idx];recent=values[-252:,eligible];n=recent.shape[1]
        if n>1:
            z=(recent-recent.mean(0))/np.maximum(recent.std(0,ddof=1),.1)
            rho=float((np.var(z.sum(1),ddof=1)-np.var(z,axis=0,ddof=1).sum())/(n*(n-1)))
        else:rho=.2
        rho=float(np.clip(rho,0,.95));B=len(dates)-20;result={'idx':idx,'rho':rho,'industry':current_g,
          'reference_weight':eligible.astype(float)/max(eligible.sum(),1),'history_start':first,'history_end':t,
          'innovation_template':values.astype(np.float32)}
        for model in c['risk_models']:
            state=self.state(record['fit_id'],model);state_dates=np.where(proxy,np.maximum(last,state['start']),t+1)
            rel=state_dates-state['start'];h=state['h'][idx,rel].astype(float);tau=state['tau'][idx,rel].astype(float);p=state['persistence'][current_g]
            total=np.zeros((B,len(idx)))
            for step in range(21):
                h=(1-p)*tau+p*h  # expected bridge update first; this day's variance prices first held interval
                total+=values[step:step+B]*np.sqrt(h)
            returns=np.expm1(total)
            if not np.isfinite(returns).all():raise FloatingPointError('Nonfinite historical block scenario')
            result[model]=returns.astype(np.float32)
        temporary=path.with_suffix('.temporary.npz');np.savez(temporary,**result);temporary.replace(path)
        write_json(meta,{'date':str(d.cal[t].date()),'risk_fit':record['fit_id'],'risk_fit_cutoff':record['fit_cutoff'],
          'assets':len(idx),'historical_blocks':B,'last_innovation_date':str(d.cal[t].date()),
          'universe_policy':'all_previously_quoted_codes',
          'missing_innovations_industry_day_proxy_fraction':float(missing.mean()),'overlapping_blocks_independent':False,
          'variance_process':'conditional expected variance path, no stochastic variance path integration',
          'config_sha256':sha256(CONFIG),'GJR_selection_sha256':sha256(OUT/'gjr/selection.json')})
        log(f'risk blocks {d.cal[t].date()}: assets={len(idx)}, blocks={B}, seconds={time.monotonic()-started:.1f}')
    def get(self,t):
        self.build(t)
        with np.load(self.folder/f'{self.d.cal[t].date()}.npz') as a:return {k:a[k] for k in a.files}

def covariance(returns,rho):
    c=cfg();C=np.atleast_2d(np.cov(np.asarray(returns,float),rowvar=False));sd=np.sqrt(np.maximum(np.diag(C),1e-12))
    target=rho*sd[:,None]*sd[None,:];np.fill_diagonal(target,sd*sd)
    lam=c['covariance_constant_correlation_shrinkage'];C=(1-lam)*C+lam*target
    C[np.diag_indices_from(C)]+=1e-10
    return C

