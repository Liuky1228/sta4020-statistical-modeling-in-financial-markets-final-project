"""Mean-variance allocation with common ES budgets and exact tail cutting planes."""
import numpy as np
import scipy.sparse as sp
import osqp
from types import SimpleNamespace
from .core import *
from .scenarios import covariance

def es_gradient(R,w,q=.95):
    X=np.asarray(R,float)-np.asarray(R,float).mean(0);loss=-(X@w);v,e=loss_tail(loss,q)
    mass=len(loss)*(1-q);tail=(loss>v).astype(float)/mass;boundary=loss==v
    if boundary.any():tail[boundary]+=(1-tail.sum())/boundary.sum()
    return e,-X.T@tail


def normal_es_gradient(C, w, multiplier):
    marginal_variance = C @ w
    sigma = np.sqrt(max(float(w @ marginal_variance), 0.))
    if sigma == 0.:
        return 0., np.zeros_like(w)
    return multiplier * sigma, (multiplier / sigma) * marginal_variance


def solve(data,t,scenario,current,frozen,model,risk_aversion,alpha_slope,alpha_only=False):
    c=cfg();idx=scenario['idx'];eligible=data.eligible(t)[idx];n=len(idx);curr=current[idx];fixed=frozen[idx]
    if current.sum()-curr.sum()>1e-8:raise ValueError('Held risk exposure absent from risk universe')
    raw=data.mu[t,idx].astype(float);valid=raw[eligible];mean=float(valid.mean());sd=max(float(valid.std()),1e-6)
    mu=alpha_slope*(np.clip(np.where(np.isfinite(raw),raw,mean)-mean,-c['alpha_cross_section_clip_std']*sd,c['alpha_cross_section_clip_std']*sd))
    lower=np.where(fixed,curr,0);upper=np.where(eligible,c['stock_cap'],curr)
    upper=np.maximum(upper,lower);upper=np.where(fixed,lower,upper)
    industry=scenario['industry'];G=len(industries());ref=scenario['reference_weight'];refindustry=np.bincount(industry,weights=ref,minlength=G)
    industry_upper=np.maximum(refindustry+c['industry_overweight'],np.bincount(industry,weights=lower,minlength=G))
    reference_returns=scenario['GARCH']@ref;_,base_es=loss_tail(-(reference_returns-reference_returns.mean()),.95)
    budget=c['ES95_budget_multiple_of_GARCH_reference']*base_es
    rank=np.argsort(-mu,kind='stable');pool=np.flatnonzero(eligible);all_order=[j for j in rank if eligible[j]]
    mandatory=set(np.flatnonzero(curr>1e-9).tolist())
    factor_risk = scenario.get('factor_risk')
    # A few stocks in every available industry prevent accidental empty industry capacity.
    for g in np.unique(industry[eligible]):mandatory.update([j for j in all_order if industry[j]==g][:5])
    for count in (c['candidate_stocks'],300,600,n):
        chosen=np.array(sorted(mandatory|set(all_order[:count])),int);chosen=chosen[upper[chosen]>1e-12]
        if upper[chosen].sum()<1-1e-8:continue
        m=len(chosen);cuts=[];use_slack=False
        if factor_risk is None:
            R = scenario[model][:,chosen].astype(float)
            C = covariance(R, float(scenario['rho']))
        else:
            C = factor_risk.covariance(idx[chosen])
        current_local=curr[chosen];lo=lower[chosen];hi=upper[chosen];H=np.zeros((G,m));H[industry[chosen],np.arange(m)]=1
        answer=None;status='not solved'
        for iteration in range(c['ES_cutting_plane_iterations']):
            extra=1 if use_slack else 0;dim=2*m+extra
            P=sp.block_diag([sp.csc_matrix(risk_aversion*C if not alpha_only else np.eye(m)*1e-8),sp.csc_matrix((m+extra,m+extra))],format='csc')
            q=np.r_[-mu[chosen],np.repeat(c['cost_one_way'],m),[10.] if use_slack else []]
            rows=[];lbs=[];ubs=[]
            def add(A,l,u):
                if extra:A=sp.hstack([A,sp.csc_matrix((A.shape[0],1))],format='csc')
                rows.append(A);lbs.extend(np.broadcast_to(l,A.shape[0]));ubs.extend(np.broadcast_to(u,A.shape[0]))
            add(sp.csc_matrix(np.r_[np.ones(m),np.zeros(m)][None,:]),1.,1.)
            add(sp.hstack([sp.eye(m),sp.csc_matrix((m,m))]),lo,hi)
            add(sp.hstack([-sp.eye(m),sp.eye(m)]),-current_local,np.inf)
            add(sp.hstack([sp.eye(m),sp.eye(m)]),current_local,np.inf)
            add(sp.hstack([sp.csc_matrix(H),sp.csc_matrix((G,m))]),-np.inf,industry_upper)
            if cuts:
                A=sp.hstack([sp.csc_matrix(np.stack(cuts)),sp.csc_matrix((len(cuts),m))])
                if extra:A=sp.hstack([A,-np.ones((len(cuts),1))],format='csc')
                rows.append(A);lbs.extend(np.repeat(-np.inf,len(cuts)));ubs.extend(np.repeat(budget,len(cuts)))
            if extra:
                rows.append(sp.csc_matrix(np.r_[np.zeros(2*m),1.][None,:]));lbs.append(0.);ubs.append(np.inf)
            solver=osqp.OSQP();solver.setup(P=sp.triu(P,format='csc'),q=q,A=sp.vstack(rows,format='csc'),l=np.array(lbs),u=np.array(ubs),
              verbose=False,eps_abs=2e-7,eps_rel=2e-7,max_iter=30000,polishing=True,adaptive_rho_interval=50)
            result=solver.solve(raise_error=False);status=result.info.status
            if result.info.status_val not in (1,2):
                # Solve the identical convex objective with an interior-point solver;
                # no weights or economic constraints are relaxed for numerical failure.
                import cvxpy as cp
                A=sp.vstack(rows,format='csc');lb=np.asarray(lbs);ub=np.asarray(ubs);xvar=cp.Variable(dim)
                goodlo=np.isfinite(lb);goodhi=np.isfinite(ub)
                constraints=[A[goodlo]@xvar>=lb[goodlo],A[goodhi]@xvar<=ub[goodhi]]
                problem=cp.Problem(cp.Minimize(1000*(.5*cp.quad_form(xvar,cp.psd_wrap(P))+q@xvar)),constraints)
                try:
                    problem.solve(solver='CLARABEL',max_iter=250,tol_gap_abs=1e-8,tol_feas=1e-8,tol_gap_rel=1e-8)
                    if problem.status in ('optimal','optimal_inaccurate') and xvar.value is not None:
                        result=SimpleNamespace(x=np.asarray(xvar.value),info=SimpleNamespace(status_val=1,status='CLARABEL '+problem.status));status=result.info.status
                except cp.error.SolverError:pass
            if result.info.status_val not in (1,2):
                if count==n and not use_slack:use_slack=True;continue
                break
            w=np.clip(result.x[:m],lo,hi);w/=w.sum();slack=max(0,float(result.x[-1])) if extra else 0.
            if factor_risk is None:
                es, gradient = es_gradient(R, w)
            else:
                es, gradient = normal_es_gradient(C, w, factor_risk.es95_multiplier)
            if alpha_only or es<=budget+slack+2e-6:
                answer=(w,es,slack);break
            cuts.append(gradient)
        if answer is None:continue
        w,es,slack=answer;weights=np.zeros(data.N);weights[idx[chosen]]=w
        if abs(weights.sum()-1)>1e-7 or weights.min()<-1e-10:raise AssertionError('Invalid fully invested target')
        if np.max(H@w-industry_upper)>2e-5 or np.max(lo-w)>2e-5 or np.max(w-hi)>2e-5:raise AssertionError('QP constraints violated')
        return weights,{'status':status,'candidates':m,'ES_cuts':len(cuts),'forecast_sigma21':float(np.sqrt(w@C@w)),
          'forecast_unexpected_ES95':es,'common_ES95_budget':budget,'ES_budget_slack':slack,'expected_alpha21':float(mu[chosen]@w),
          'target_turnover_l1':float(np.abs(weights-current).sum()),'frozen_weight':float(lower.sum()),
          'fixed_positions_above_stock_cap':int((lower>c['stock_cap']+1e-8).sum()),'alpha_only':alpha_only}
    raise RuntimeError(f'Allocation failed {data.cal[t].date()} {model}: {status}')

