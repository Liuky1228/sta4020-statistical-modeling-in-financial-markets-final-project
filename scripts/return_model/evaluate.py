import numpy as np
import pandas as pd
from scipy.stats import rankdata,norm
from .common import *
from .s1 import ridge_fit

def baselines():
    f=samples();X=array('features40');N=len(metadata()[1]);years=cfg()['validation_years']+cfg()['OOS_years']
    for year in years:
        train=f.loc[train_mask(f,year,'S3')];pred=f.loc[f.decision_date.dt.year.eq(year)]
        scaler=read(DATA/f'scalers/S2_{year}.json')['X']
        def chunks():
            for a in range(0,len(train),65536):
                q=train.iloc[a:a+65536]
                x,_=normalize(X[q.origin_index.to_numpy(),q.symbol_index.to_numpy()],scaler)
                yield x,q.return_21_simple.to_numpy(float)
        beta,_,_=ridge_fit(chunks(),cfg()['ridge_alpha'])
        counts=train.groupby('symbol_index').return_21_simple.count()
        means=train.groupby('symbol_index').return_21_simple.mean();pooled=float(train.return_21_simple.mean())
        shrunk=means.where(counts>=25,pooled)
        frame=pred[['row_id','decision_date','target_end_date','return_21_simple']].copy()
        frame['historical_mean']=pred.symbol_index.map(shrunk).fillna(pooled).to_numpy()
        values=[]
        for a in range(0,len(pred),65536):
            q=pred.iloc[a:a+65536];x,_=normalize(X[q.origin_index.to_numpy(),q.symbol_index.to_numpy()],scaler)
            values.append((x@beta[:-1]+beta[-1]).ravel())
        frame['linear_ridge']=np.concatenate(values)
        write_frame(OUT/f'baselines/baselines_{year}.parquet',frame)
        log(f'arithmetic historical-mean / Ridge controls {year}')

def hac_mean_test(values,lags=21):
    x=np.asarray(values,float);x=x[np.isfinite(x)];n=len(x)
    if n<3:return {'n':n,'mean':None,'HAC_se':None,'t_stat':None}
    u=x-x.mean();variance=float(u@u/n)
    for k in range(1,min(lags,n-1)+1):variance+=2*(1-k/(lags+1))*float(u[k:]@u[:-k]/n)
    se=np.sqrt(max(variance,0)/n)
    t=float(x.mean()/se) if se>0 else None
    return {'n':n,'mean':float(x.mean()),'HAC_se':float(se),'t_stat':t,
      'normal_approx_two_sided_p':float(2*norm.sf(abs(t))) if t is not None else None,'HAC_lags':lags}

def corr(a,b):
    if len(a)<cfg()['minimum_assets_IC'] or np.std(a)==0 or np.std(b)==0:return np.nan
    return float(np.corrcoef(a,b)[0,1])

def export_signals():
    """Allocation interface excludes all future realized outcomes and validity flags."""
    columns=['row_id','symbol','decision_date','execution_date','predicted_return_21_simple','model_fit_cutoff','latest_training_label_end']
    rows=[]
    for year in cfg()['validation_years']+cfg()['OOS_years']:
        p=pd.read_parquet(OUT/f'predictions/predictions_{year}.parquet')
        signal=p[columns].copy()
        assert len(signal)==len(p) and signal.row_id.is_unique and np.isfinite(signal.predicted_return_21_simple).all()
        assert signal.model_fit_cutoff.lt(signal.decision_date).all()
        assert signal.latest_training_label_end.le(signal.model_fit_cutoff).all()
        signal['forecast_horizon_sessions']=21
        signal['execution_lag_sessions']=1
        write_frame(OUT/f'signals/signals_{year}.parquet',signal)
        rows.append({'year':year,'rows':len(signal),'outcome_columns_excluded':True,'past_only_model_provenance':True})
    write_json(OUT/'signals/handoff_checks.json',{'passed':True,'annual':rows,'total_rows':sum(r['rows'] for r in rows),
      'target_type':'21-session arithmetic total return, before execution costs',
      'allocation_input':'Use these outcome-free signals. Future label validity and realized returns are absent by construction.',
      'last_execution_date':'NaT when next session is beyond the frozen available calendar; signal itself is retained.'})

def metric_tables(frame,predcol):
    records=[];quintiles=[]
    for date,g in frame.groupby('decision_date',sort=True):
        x=g[predcol].to_numpy(float);y=g.return_21_simple.to_numpy(float)
        ok=np.isfinite(x)&np.isfinite(y);x=x[ok];y=y[ok]
        if not len(x):continue
        records.append({'decision_date':date,'stocks':len(x),'MSE':float(np.mean((x-y)**2)),
          'MAE':float(np.mean(abs(x-y))),'IC':corr(x,y),'RankIC':corr(rankdata(x),rankdata(y))})
        if len(x)>=20 and np.std(x)>0:
            order=np.argsort(x,kind='stable')
            for group,indices in enumerate(np.array_split(order,5),1):
                quintiles.append({'decision_date':date,'quintile':group,'mean_realized_21d':float(np.mean(y[indices])),
                  'mean_predicted_21d':float(np.mean(x[indices]))})
    d=pd.DataFrame(records);q=pd.DataFrame(quintiles)
    summary={'dates':len(d),'samples':int(d.stocks.sum()),'date_mean_MSE':float(d.MSE.mean()),'date_mean_MAE':float(d.MAE.mean()),
      'IC':hac_mean_test(d.IC,cfg()['HAC_lags']),'RankIC':hac_mean_test(d.RankIC,cfg()['HAC_lags'])}
    if len(q):summary['quintiles']={str(int(k)):float(v) for k,v in q.groupby('quintile').mean_realized_21d.mean().items()}
    return d,q,summary

def evaluate():
    export_signals()
    years=cfg()['validation_years']+cfg()['OOS_years'];frames=[]
    for year in years:
        p=pd.read_parquet(OUT/f'predictions/predictions_{year}.parquet')
        b=pd.read_parquet(OUT/f'baselines/baselines_{year}.parquet',columns=['row_id','historical_mean','linear_ridge'])
        p=p.merge(b,on='row_id',how='left',validate='one_to_one');frames.append(p)
    f=pd.concat(frames,ignore_index=True)
    assert f.row_id.is_unique and np.isfinite(f[['predicted_return_21_simple','historical_mean','linear_ridge']]).all().all()
    assert f.model_fit_cutoff.lt(f.decision_date).all() and f.latest_training_label_end.le(f.model_fit_cutoff).all()
    lock=read(OUT/'locked_selection.json');assert not lock['OOS_metrics_used_for_selection']
    panels={
      'development_2018_2019':f.decision_date.between('2018-01-01','2019-12-31')&f.target_end_date.le('2019-12-31'),
      'primary_OOS_2020_2025':f.decision_date.between('2020-01-01','2025-12-31')&f.target_end_date.le('2025-12-31'),
      'confirmation_2026':f.decision_date.ge('2026-01-01')&f.target_end_date.le('2026-11-06')}
    summaries={};yearly=[]
    for panel,mask in panels.items():
        valid=f.loc[mask&f.S3_label_valid];summaries[panel]={}
        for method,col in [('STOCK_JEPA','predicted_return_21_simple'),('historical_mean','historical_mean'),('linear_Ridge','linear_ridge')]:
            daily,q,summary=metric_tables(valid,col);summaries[panel][method]=summary
            write_frame(OUT/f'evaluation/{panel}_{method}_daily.parquet',daily)
            write_frame(OUT/f'evaluation/{panel}_{method}_quintiles.parquet',q)
            for year,g in daily.groupby(daily.decision_date.dt.year):
                yearly.append({'panel':panel,'method':method,'year':int(year),'dates':len(g),'MSE':float(g.MSE.mean()),
                  'MAE':float(g.MAE.mean()),'IC':float(g.IC.mean()),'RankIC':float(g.RankIC.mean())})
    write_frame(OUT/'evaluation/yearly_metrics.parquet',pd.DataFrame(yearly))
    missing=[]
    for year,g in f.groupby(f.decision_date.dt.year):
        missing.append({'decision_year':int(year),'inference_rows':len(g),'valid_endpoint_labels':int(g.S3_label_valid.sum()),
          'right_censored_labels':int(g.target_end_date.isna().sum()),
          'unobserved_endpoint_within_available_calendar':int((g.target_end_date.notna()&~g.S3_label_valid).sum())})
    write_frame(OUT/'evaluation/label_coverage.parquet',pd.DataFrame(missing))
    report={'panels':summaries,'selection':lock,'single_seed':True,'full_predictions':len(f),'label_coverage_by_year':missing,
      'prediction_range':{'minimum':float(f.predicted_return_21_simple.min()),'maximum':float(f.predicted_return_21_simple.max()),
        'below_minus_one':int(f.predicted_return_21_simple.lt(-1).sum()),'posthoc_forecast_clipping':False},
      'incomplete_labels_kept_in_predictions':int((~f.S3_label_valid).sum()),
      'units':'Returns decimal, IC correlation decimal (multiply by100 only when displaying percent)',
      'IC_target':'arithmetic 21-session total-return label, unlike original paper log-return IC',
      'uncertainty':'HAC Bartlett 21 lags is an approximation; does not eliminate selection/multiple-testing risk or all serial dependence',
      'no_portfolio_backtest':'Quintiles summarize future labels on overlapping forecast dates. They are not executable portfolio NAV, Sharpe, or annualized returns.',
      'baseline':'Both controls use the same completed historical S3 labels, eligible inference origins, and fit cutoff; mean needs25 stock labels then pooled fallback',
      'limitations':['One fixed seed; no performance guarantee','No cost-adjusted portfolio, covariance, ES or drawdown claims from return prediction alone',
        'Unavailable terminal endpoint labels remain missing; predictive metrics condition on observable endpoints and may have missing-outcome bias',
        'S2 trains on complete holding paths and may overrepresent continuously trading securities']}
    write_json(OUT/'evaluation/summary.json',report)
    lines=['STA4020 收益模型执行报告','',f'配置：{CFG_PATH}','STOCK-JEPA主模型：S1年度样本外先验 -> S2四层Transformer/先验锚点/增量修正 -> S3冻结表征的非线性MLP。',
      '主目标：t+1收盘至t+22收盘的21日算术收益，MSE。输入126×40；MLP输入312维。',
      f'2018—2019开发验证选择固定S2训练{lock["S2_epochs"]}轮、S3训练{lock["S3_epochs"]}轮；每轮更新上限1000。2020—2026按年扩展重训，未用OOS指标选checkpoint。',
      '选轮时分别使用各验证年年末已实现的标签，并对两个年度的损失取等权平均；下方开发期汇总使用整个2018—2019区间、统一以2019年末为标签截止并按日期合并，数值不必与选轮损失相同。','',
      '以下MSE/MAE按日期等权；IC/RankIC显示相关系数乘100；不是预测正确率或投资收益率。']
    for panel,methods in summaries.items():
        lines+=['',panel]
        for method,m in methods.items():
            lines.append(f'{method}: 日期{m["dates"]}，样本{m["samples"]:,}，MSE={m["date_mean_MSE"]:.8f}，MAE={m["date_mean_MAE"]:.6f}，IC={100*m["IC"]["mean"]:.3f}%，RankIC={100*m["RankIC"]["mean"]:.3f}%')
    lines+=['','尚未进行组合风险优化或可交易净值回测。分层统计不能直接年化或当作实际组合收益。',
      '未实现标签保留在预测文件，指标只对已知有效标签计算；退市/端点缺失可能造成评价条件选择偏差。',
      '本次为单随机种子结果；既有历史退市终止补偿缺口仍需在实际组合持仓涉及时处理。']
    (OUT/'收益模型执行报告.txt').write_text('\n'.join(lines)+'\n','utf-8')
    try:plots(summaries)
    except ImportError as e:log(f'Plot dependency unavailable: {e}')
    log('Return forecasting evaluation complete')

def plots(summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from figure_style import apply_style,save_figure,LABELS
    apply_style()
    folder=OUT/'evaluation';fig,axes=plt.subplots(2,1,figsize=(11,7),sharex=True)
    for method in ['STOCK_JEPA','historical_mean','linear_Ridge']:
        parts=[]
        for panel in ['primary_OOS_2020_2025','confirmation_2026']:
            parts.append(pd.read_parquet(folder/f'{panel}_{method}_daily.parquet'))
        d=pd.concat(parts).sort_values('decision_date').set_index('decision_date')
        axes[0].plot(d.index,d.IC.rolling(63,min_periods=30).mean()*100,label=LABELS[method],lw=1)
        axes[1].plot(d.index,d.RankIC.rolling(63,min_periods=30).mean()*100,label=LABELS[method],lw=1)
    for ax,title in zip(axes,['Mean IC over 63 forecast dates (%)','Mean RankIC over 63 forecast dates (%)']):
        ax.axhline(0,color='black',lw=.6);ax.set_title(title);ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();save_figure(fig,folder/'rolling_IC');plt.close(fig)
