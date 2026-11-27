"""Risk-only copula estimation, finite innovations and arithmetic scenario simulation.

Run with .venv-return (CUDA). This module deliberately never imports the return
model or the Numba marginal estimator. All histories are sliced at decision time.
"""
import gc,time
import numpy as np
import pandas as pd
import torch
from scipy.special import stdtr,stdtrit,gammaln
from scipy.linalg import cho_factor,cho_solve
from .common import *

def kendall_matrix(history,device='cuda'):
    """Exact pairwise-complete Kendall tau-b, including ties and missing values."""
    v=torch.as_tensor(history,dtype=torch.float32,device=device);T,N=v.shape
    pairs=np.triu_indices(T,1);num=torch.zeros((N,N),device=device);den=num.clone()
    valid=torch.isfinite(v).float();days=(valid.T@valid).cpu().numpy()
    for j in range(0,len(pairs[0]),4096):
        a=v[pairs[0][j:j+4096]];b=v[pairs[1][j:j+4096]]
        ok=torch.isfinite(a)&torch.isfinite(b);s=torch.where(ok,torch.sign(a-b),0)
        num+=s.T@s;den+=torch.abs(s).T@ok.float()
    denom=torch.sqrt(den*den.T);tau=torch.where(denom>0,num/denom,0).cpu().numpy().astype(float)
    tau[days<cfg()['correlation_min_pair_days']]=0
    latent=np.sin(np.pi*np.clip(tau,-1,1)/2);np.fill_diagonal(latent,1)
    return latent,days

def regularize(raw,shrink):
    c=cfg();N=len(raw)
    rho=float((raw.sum()-np.trace(raw))/(N*(N-1))) if N>1 else 0.
    rho=float(np.clip(rho,-1/max(N-1,1)+1e-5,.95))
    target=np.full_like(raw,rho);np.fill_diagonal(target,1.)
    a=(1-shrink)*raw+shrink*target;a=(a+a.T)/2
    val,vec=np.linalg.eigh(a);before=float(val.min());val=np.maximum(val,c['PSD_eigenvalue_floor'])
    a=(vec*val)@vec.T;sd=np.sqrt(np.diag(a));a=a/sd[:,None]/sd[None,:]
    return a,{'minimum_eigenvalue_before_projection':before,'projection_required':before<c['PSD_eigenvalue_floor'],
      'minimum_eigenvalue_after_projection':float(np.linalg.eigvalsh(a)[0]),'shrinkage':shrink,
      'shrinkage_target':'constant_correlation','target_average_correlation':rho}

def load_state(t,name):
    record=fit_for_date(t);path=OUT/f'filtered/{name}/{record["fit_id"]}.npz'
    with np.load(path) as a:state={k:a[k] for k in a.files}
    state['parameters']=read(OUT/f'marginal/{name}/{record["fit_id"]}.json');state['record']=record
    return state

def build_margins(state,t,idx):
    c=cfg();start=int(state['start']);first=max(start,t-c['marginal_window']+1)
    days=np.arange(first,t+1);u=state['u'][:,days-start].T.astype(float)
    member=array('membership')[days-1];hist_g=array('industry_id')[days-1];nowg=array('industry_id')[t,idx]
    pools={}
    for g in np.unique(nowg):
        v=u[(hist_g==g)&member&np.isfinite(u)];pools[int(g)]=v
    globalpool=u[member&np.isfinite(u)]
    values=[];rawmeans=[];rawstds=[];counts=[];source=[];owncounts=[]
    grid=c['industry_margin_grid_size']
    for i,g in zip(idx,nowg):
        v=u[:,i];v=v[np.isfinite(v)];owncounts.append(len(v));src='stock'
        if len(v)<c['marginal_min_stock_observations']:
            v=pools[int(g)];src='industry'
            if len(v)<c['marginal_min_stock_observations']:v=globalpool;src='market'
        if len(v)<30:raise ValueError('Insufficient causal innovation history')
        mean=float(v.mean());sd=float(v.std());
        if not sd>1e-8:raise ValueError('Degenerate empirical innovation margin')
        if src!='stock':
            v=np.quantile(v,(np.arange(grid)+.5)/grid)
            mean=float(v.mean());sd=float(v.std())
        v=np.sort((v-mean)/sd)
        # Finite empirical inverse CDF itself has exactly zero mean and unit variance.
        v=(v-v.mean())/v.std();values.append(v);rawmeans.append(mean);rawstds.append(sd);counts.append(len(v));source.append(src)
    width=max(counts);table=np.zeros((len(idx),width),np.float32)
    for k,v in enumerate(values):table[k,:len(v)]=v;table[k,len(v):]=v[-1]
    return {'table':table,'count':np.array(counts),'raw_mean':np.array(rawmeans),'raw_std':np.array(rawstds),
      'source':source,'own_count':np.array(owncounts),'values':values,'history_start':first}

def margin_cdf(margins,actual):
    p=np.full(len(actual),np.nan)
    for j,v in enumerate(margins['values']):
        if np.isfinite(actual[j]):
            x=(actual[j]-margins['raw_mean'][j])/margins['raw_std'][j]
            rank=np.searchsorted(v,x,side='right');p[j]=(rank+.5)/(len(v)+1)
    return np.clip(p,1e-5,1-1e-5)

def copula_score(p,R,df):
    ok=np.isfinite(p);p=p[ok];R=R[np.ix_(ok,ok)];d=len(p)
    if d<30:return np.nan
    q=stdtrit(df,p);factor=cho_factor(R,lower=True,check_finite=False)
    quad=q@cho_solve(factor,q,check_finite=False);logdet=2*np.log(np.diag(factor[0])).sum()
    mult=gammaln((df+d)/2)-gammaln(df/2)-d/2*np.log(df*np.pi)-.5*logdet-(df+d)/2*np.log1p(quad/df)
    uni=gammaln((df+1)/2)-gammaln(df/2)-.5*np.log(df*np.pi)-(df+1)/2*np.log1p(q*q/df)
    return float(-(mult-uni.sum())/d)

def select_joint(name):
    dest=OUT/'joint_selection.json'
    if dest.exists():
        d=read(dest)
        if d['config_sha256']!=sha256(CONFIG):raise ValueError('Config changed')
        if d.get('shrinkage_target')=='constant_correlation':
            if d.get('dependence_config_sha256')!=sha256(ROOT/'config/risk_dependence_v1.json'):raise ValueError('Dependence config changed')
            return d
        write_json(OUT/'validation/rejected_identity_shrinkage_selection.json',d)
        old=OUT/'validation/copula_scores.parquet'
        if old.exists():write_frame(OUT/'validation/rejected_identity_copula_scores.parquet',pd.read_parquet(old))
    cal,_=metadata();c=cfg();rows=[]
    for t in plan():
        if cal[t].year not in c['validation_years']:continue
        state=load_state(t,name);idx=np.flatnonzero(array('membership')[t]&array('listed')[t])
        past=state['u'][idx,t-251-int(state['start']):t+1-int(state['start'])].T
        raw,_=kendall_matrix(past);marg=build_margins(state,t,idx)
        p=margin_cdf(marg,state['u'][idx,t+1-int(state['start'])])
        for lam in c['correlation_shrinkage_candidates']:
            R,_=regularize(raw,lam)
            for df in c['copula_degrees_of_freedom_candidates']:
                rows.append({'date':cal[t],'shrinkage':lam,'df':df,'negative_log_copula_density_per_asset':copula_score(p,R,df),'observed_assets':int(np.isfinite(p).sum())})
        log(f'joint validation {cal[t].date()}')
    scores=pd.DataFrame(rows);write_frame(OUT/'validation/copula_scores.parquet',scores)
    group=scores.groupby(['shrinkage','df']).negative_log_copula_density_per_asset.mean().sort_values();best=group.index[0]
    result={'shrinkage':float(best[0]),'df':int(best[1]),'mean_validation_negative_log_density_per_asset':float(group.iloc[0]),
      'shrinkage_target':'constant_correlation',
      'dependence_config_sha256':sha256(ROOT/'config/risk_dependence_v1.json'),
      'selection_metric':'one-day ahead pseudo-copula log score, 2018-2019 risk snapshots only',
      'snapshot_dates':int(scores.date.nunique()),'return_forecasts_used':False,'config_sha256':sha256(CONFIG)}
    write_json(dest,result);return result

class InnovationSampler:
    def __init__(self,R,df,margins,seed,device='cuda'):
        self.device=device;self.df=df;self.chol=torch.as_tensor(np.linalg.cholesky(R),dtype=torch.float32,device=device)
        self.table=torch.as_tensor(margins['table'],device=device);self.count=torch.as_tensor(margins['count'],device=device)
        self.gen=torch.Generator(device=device);self.gen.manual_seed(int(seed));self.cpu=np.random.default_rng(int(seed)+9871)
    def draw(self,M):
        z=torch.randn((M,len(self.count)),generator=self.gen,device=self.device)@self.chol.T
        scale=torch.as_tensor(np.sqrt(self.cpu.chisquare(self.df,M)/self.df),dtype=torch.float32,device=self.device)
        latent=z/scale[:,None]
        p=student_cdf_even(latent,self.df)
        ranks=torch.floor(p*self.count).long()
        ranks=torch.minimum(ranks,self.count.long()-1)
        return torch.gather(self.table,1,ranks.T).T

def student_cdf_even(x,df):
    """Exact finite polynomial for positive even Student df (GPU, no CPU CDF transfers)."""
    if int(df)!=df or df%2:raise ValueError('This exact CDF recurrence requires even positive df')
    square=df/(df+x*x);s=x/torch.sqrt(df+x*x)
    coef=[1.]
    for k in range(1,df//2):coef.append(coef[-1]*(2*k-1)/(2*k))
    polynomial=torch.full_like(x,coef[-1])
    for a in coef[-2::-1]:polynomial=polynomial*square+a
    return torch.clamp(.5+.5*s*polynomial,0,1)

def scalar_risk(loss):
    result={}
    for q in cfg()['VaR_levels']:
        v,e=loss_tail(loss,q);result[f'VaR{int(q*100)}']=v;result[f'ES{int(q*100)}']=e
    return result

def stock_risk(R):
    center=R-R.mean(axis=0);out={'scenario_mean':R.mean(axis=0),'sigma21':R.std(axis=0,ddof=1)}
    for label,loss in [('raw',-R),('unexpected',-center)]:
        for q in cfg()['VaR_levels']:
            v=np.quantile(loss,q,axis=0,method='inverted_cdf')
            es=v+np.maximum(loss-v,0).sum(axis=0)/(len(R)*(1-q))
            out[f'{label}_VaR{int(q*100)}']=v;out[f'{label}_ES{int(q*100)}']=es
    rank=pd.Series(out['sigma21']).rank(pct=True).to_numpy();rank2=pd.Series(out['unexpected_ES95']).rank(pct=True).to_numpy()
    out['risk_percentile']=np.maximum(rank,rank2)
    out['risk_band']=np.where(out['risk_percentile']>.9,'high',np.where(out['risk_percentile']>.7,'medium','normal'))
    out['single_stock_cap']=np.where(out['risk_percentile']>.9,.01,np.where(out['risk_percentile']>.7,.02,.05))
    return out

def reference_weights(t,idx):
    valid=array('listed')[t,idx]&array('observed')[t,idx]&array('status_known')[t,idx]&~array('is_st')[t,idx]&~array('is_suspended')[t,idx]
    w=valid.astype(float)
    if not w.sum():raise ValueError('Empty reference probe')
    return w/w.sum()

def observed_probe(idx,w,entry,end):
    cal,_=metadata();result={'entry_date':str(cal[entry].date()) if entry<len(cal) else None,
      'outcome_date':str(cal[end].date()) if end<len(cal) else None,'outcome_complete':end<len(cal)}
    if end>=len(cal):return result
    used=w>0;ii=idx[used];a=array('valuation_adjusted_close')[entry,ii];b=array('valuation_adjusted_close')[end,ii]
    ok=np.isfinite(a)&np.isfinite(b)&(a>0);coverage=float(w[used][ok].sum())
    stale=(array('valuation_stale_sessions')[entry,ii]>0)|(array('valuation_stale_sessions')[end,ii]>0)
    result.update({'label_weight_coverage':coverage,'stale_mark_weight':float(w[used][stale].sum()),
      'fresh_quote_label':bool(ok.all()&~stale.any()),'actual_raw_loss':float(-np.dot(w[used],b/a-1)) if ok.all() else None})
    return result

def simulate_snapshot(t,name,selection):
    cal,symbols=metadata();c=cfg();date=str(cal[t].date());folder=OUT/f'snapshots/{date}';done=folder/'complete.json'
    if done.exists() and read(done)['copula']==selection:return
    folder.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    primary=load_state(t,name);baseline=load_state(t,'GARCH');idx=np.flatnonzero(array('membership')[t]&array('listed')[t]);N=len(idx);M=c['scenarios']
    start=int(primary['start']);raw,pairdays=kendall_matrix(primary['u'][idx,t-251-start:t+1-start].T)
    R,projection=regularize(raw,selection['shrinkage']);marg=build_margins(primary,t,idx)
    seed=c['seed']+int(t)*101;sampler=InnovationSampler(R,selection['df'],marg,seed)
    np.savez_compressed(folder/'dependence_and_margins.npz',idx=idx,latent_correlation=R.astype(np.float32),pair_days=pairdays.astype(np.int16),
      margin_values=marg['table'],margin_counts=marg['count'],margin_raw_mean=marg['raw_mean'],margin_raw_std=marg['raw_std'])
    paths=np.lib.format.open_memmap(folder/'holding_cumulative_log_paths.npy',mode='w+',dtype='float32',shape=(22,M,N));paths[0]=0
    hs=[];taus=[];alphas=[];betas=[];g=array('industry_id')[t,idx]
    for state in (primary,baseline):
        rel=t+1-int(state['start']);hs.append(torch.as_tensor(state['h'][idx,rel].copy(),device='cuda').repeat(M,1))
        taus.append(torch.as_tensor(state['tau'][idx,rel].copy(),device='cuda'))
        alphas.append(torch.as_tensor(np.array(state['parameters']['alpha'])[g],dtype=torch.float32,device='cuda'))
        betas.append(torch.as_tensor(np.array(state['parameters']['beta'])[g],dtype=torch.float32,device='cuda'))
    total=[torch.zeros((M,N),device='cuda'),torch.zeros((M,N),device='cuda')]
    for step in range(22):
        innovation=sampler.draw(M)
        for k in range(2):
            eps=torch.sqrt(hs[k])*innovation
            if step>0:total[k]+=eps
            hs[k]=(1-alphas[k]-betas[k])*taus[k]+alphas[k]*eps.square()+betas[k]*hs[k]
        if step>0:paths[step]=total[0].cpu().numpy()
    paths.flush();del paths
    results=[torch.expm1(a).cpu().numpy() for a in total]
    if not all(np.isfinite(a).all() for a in results):raise FloatingPointError('Nonfinite scenario; no scenario dropping allowed')
    # Separate deterministic stream for one-day risk probes; never use future realized returns.
    daily_sampler=InnovationSampler(R,selection['df'],marg,seed+1)
    np.save(folder/'daily_innovation_template.npy',daily_sampler.draw(M).cpu().numpy())
    w=reference_weights(t,idx);risk=stock_risk(results[0]);cov=np.cov(results[0].astype(float),rowvar=False)
    np.save(folder/'arithmetic_covariance21.npy',cov)
    np.save(folder/'arithmetic_scenarios21.npy',results[0]);np.save(folder/'garch_arithmetic_scenarios21.npy',results[1])
    frame=pd.DataFrame({'date':cal[t],'symbol':np.asarray(symbols)[idx],'symbol_index':idx,'industry_id':g,
      'daily_sigma':np.sqrt(primary['h'][idx,t+1-start]),'margin_source':marg['source'],
      'own_margin_observations':marg['own_count'],'raw_innovation_mean':marg['raw_mean'],'raw_innovation_std':marg['raw_std'],
      'reference_weight':w,**risk})
    missing=~np.isfinite(array('company_features6')[t,idx]);frame['missing_company_features']=missing.sum(axis=1)
    frame['risk_data_reliable']=(marg['own_count']>=126)&(missing.sum(axis=1)<=2)&array('status_known')[t,idx]
    frame['allow_new_buy']=frame.risk_data_reliable.to_numpy()&array('can_buy')[t,idx]
    # This is a signal at t, not an assumption that t+1 limit-up stocks are executable.
    amount=np.asarray(array('amount')[max(0,t-20):t+1,idx],float);good=np.isfinite(amount)&(amount>0)
    adv=np.divide(np.where(good,amount,0).sum(0),good.sum(0),out=np.full(N,np.nan),where=good.sum(0)>0)
    frame['ADV21_amount']=adv;frame['liquidity_percentile']=pd.Series(adv).rank(pct=True).to_numpy()
    frame['liquidity_warning']=frame.liquidity_percentile<.1
    wp=results[0]@w;unexpected=-(wp-wp.mean());v,e=loss_tail(unexpected,.95)
    sigma=float(np.sqrt(w@cov@w))
    # Fractional tail weights yield coherent Euler ES contributions, including ties.
    tail=np.maximum(unexpected-v,0)>0;mass=M*.05;tailw=tail.astype(float)/mass
    remainder=1-tailw.sum();boundary=unexpected==v
    if boundary.any():tailw[boundary]+=remainder/boundary.sum()
    frame['reference_volatility_contribution']=w*(cov@w)/sigma
    frame['reference_ES95_contribution']=w*((-(results[0]-results[0].mean(axis=0))).T@tailw)
    write_frame(folder/'risk_signals.parquet',frame)
    probes=[]
    for label,rr in zip(('GARCH_X','GARCH_control'),results):
        portfolio=rr@w;row={'decision_date':cal[t],'model':label,'scenario_mean':float(portfolio.mean()),'sigma':float(portfolio.std(ddof=1)),
          **{'raw_'+k:v for k,v in scalar_risk(-portfolio).items()},**{'unexpected_'+k:v for k,v in scalar_risk(-(portfolio-portfolio.mean())).items()},
          **observed_probe(idx,w,t+1,t+22)}
        probes.append(row)
    write_frame(folder/'reference_21day_probe.parquet',pd.DataFrame(probes))
    industryweights=np.bincount(g,weights=w,minlength=len(industries()));cap=frame.single_stock_cap.to_numpy()
    certificate={'reference':'equal weights among genuine decision-day quotes, known status, non-ST, non-suspended members',
      'active_stocks':int((w>0).sum()),'weights_sum':float(w.sum()),'max_cap_excess':float(np.max(w-cap)),
      'reference_sigma21_budget':sigma,'reference_unexpected_ES95_budget':e,'industry_weights':industryweights.tolist(),
      'industry_upper_bounds':np.minimum(1,industryweights+c['industry_overweight_limit']).tolist(),
      'full_universe_reference_feasible':bool(np.max(w-cap)<1e-10),'top_K_feasibility_proven':False,
      'execution_feasibility_proven':False,'return_forecasts_used':False}
    write_json(folder/'risk_budget_feasibility.json',certificate)
    write_json(done,{'decision_date':date,'fit_id':primary['record']['fit_id'],'stocks':N,'scenarios':M,'bridge_steps':1,'holding_steps':21,
      'path_shape':[22,M,N],'marginal_model':name,'copula':selection,'PSD_diagnostics':projection,'margin_fallbacks':int(sum(s!='stock' for s in marg['source'])),
      'covariance_source':'sample covariance of simulated arithmetic returns, not latent copula correlation',
      'return_forecasts_used':False,'elapsed_seconds':time.monotonic()-started,'seed':seed,'config_sha256':sha256(CONFIG)})
    del primary,baseline,hs,total,results;gc.collect();torch.cuda.empty_cache()
    log(f'snapshot {date}: {N} stocks, 10000 x 22 steps, seconds={time.monotonic()-started:.1f}')

def run_joint():
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=True
    if not torch.cuda.is_available():raise RuntimeError('CUDA required for full joint pipeline')
    name=tag(read(OUT/'marginal_selection.json')['company_penalty']);selection=select_joint(name)
    for t in plan():simulate_snapshot(int(t),name,selection)
    cal,_=metadata();latest=len(cal)-1
    if latest not in plan():simulate_snapshot(latest,name,selection)
    write_json(OUT/'joint_complete.json',{'complete':True,'scheduled_snapshots':len(plan()),'latest_snapshot':str(cal[-1].date()),
      'snapshots':len(plan())+int(latest not in plan()),'selection':selection})

if __name__=='__main__':run_joint()
