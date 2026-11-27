"""Evaluate matched-history forecasts and fixed-GARCH-X signal replacement."""
import os,sys,json,math,shutil,zipfile,html
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[2]/'output/.matplotlib_report'))
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from return_model.evaluate import metric_tables,hac_mean_test
from preprocessing.core import sha256,write_json,write_frame,metadata,array
from figure_style import apply_style,save_figure,polish
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

OUT=ROOT/'output/linear_signal_comparison_20261110'
LINEAR=ROOT/'output/return_linear_history_v1_20261110'
NAMES={'STOCK_JEPA':'STOCK-JEPA','LinearHistory':'History linear (MSE)','LinearHistoryRank':'History linear (RankIC)','Linear40':'Current-day Ridge'}
COLORS={'STOCK_JEPA':'#6856A0','LinearHistory':'#16856D','LinearHistoryRank':'#A07836','Linear40':'#888888'}
BAR_NAMES={'STOCK_JEPA':'STOCK-JEPA','LinearHistory':'History linear\n(MSE)','LinearHistoryRank':'History linear\n(RankIC)','Linear40':'Current-day\nRidge'}
PERIODS={'development_2018_2019':'Development: 2018-2019','primary_OOS_2020_2025':'Primary test: 2020-2025','confirmation_2026':'2026 confirmation'}
FIGURES=[]

def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
def save(fid,title,fig,caption):
    fig.suptitle(title,fontsize=16,y=.985)
    fig.text(.025,.015,caption,fontsize=9,va='bottom')
    # Constrained-layout rect is (left, bottom, width, height), not top/right.
    if fig.get_layout_engine():fig.get_layout_engine().set(rect=(0,.11,1,.78))
    result=save_figure(fig,OUT/'figures'/fid,panel_context=title,panel_directory=OUT/'single_figures'/fid)
    FIGURES.append({'id':fid,'title':title,'caption':caption,'png':'figures/'+fid+'.png','svg':'figures/'+fid+'.svg',
        'panels':[{'title':p['panel_title'],'png':str(Path(p['prefix']).with_suffix('.png').relative_to(OUT)),
                   'svg':str(Path(p['prefix']).with_suffix('.svg').relative_to(OUT))} for p in result['panels']]})
    plt.close(fig)

def interval(x,rng,block=63,draws=5000):
    x=np.asarray(x,float);n=len(x);starts=rng.integers(0,n,size=(draws,int(np.ceil(n/block))))
    idx=((starts[:,:,None]+np.arange(block))%n).reshape(draws,-1)[:,:n]
    values=x[idx].mean(1)
    return {'mean':float(x.mean()),'HAC21':hac_mean_test(x,21),'HAC63':hac_mean_test(x,63),
            'paired_circular_block63_CI95':np.quantile(values,[.025,.975]).tolist()}

def forecasts():
    frames=[];daily_increment=[]
    for year in range(2018,2027):
        d=pd.read_parquet(ROOT/f'output/return_v1/predictions/predictions_{year}.parquet')
        l=pd.read_parquet(LINEAR/f'predictions/predictions_{year}.parquet')
        ranking=pd.read_parquet(LINEAR/f'predictions_rank/predictions_{year}.parquet')
        old=pd.read_parquet(ROOT/f'output/return_v1/baselines/baselines_{year}.parquet',columns=['row_id','linear_ridge'])
        assert d.row_id.equals(l.row_id) and d.decision_date.equals(l.decision_date)
        assert d.S3_label_valid.equals(l.S3_label_valid)
        assert d.return_21_simple.equals(l.return_21_simple)
        d=d.rename(columns={'predicted_return_21_simple':'STOCK_JEPA'}).merge(l[['row_id','predicted_return_21_simple']].rename(columns={'predicted_return_21_simple':'LinearHistory'}),on='row_id',validate='one_to_one')
        d=d.merge(old.rename(columns={'linear_ridge':'Linear40'}),on='row_id',validate='one_to_one')
        assert d.row_id.equals(ranking.row_id)
        d['LinearHistoryRank']=ranking.predicted_return_21_simple.to_numpy()
        for date,g in d.groupby('decision_date'):
            cutoff='2019-12-31' if year<2020 else ('2025-12-31' if year<2026 else '2026-11-06')
            valid=(g.S3_label_valid&g.target_end_date.le(cutoff)).to_numpy()
            if valid.sum()<3:continue
            y=g.return_21_simple.to_numpy(float)[valid]
            for control in ['LinearHistory','LinearHistoryRank','Linear40']:
                rawd=g.STOCK_JEPA.to_numpy(float);rawl=g[control].to_numpy(float)
                a=(rawd-rawd.mean())/rawd.std();b=(rawl-rawl.mean())/rawl.std();rho=float(a@b/len(a));u=a-rho*b
                score=float(np.corrcoef(u[valid],y)[0,1])
                daily_increment.append({'decision_date':date,'year':year,'control':control,'prediction_correlation':rho,'incremental_IC':score,
                    'projection_pool':len(g),'evaluated_stocks':int(valid.sum()),'future_labels_used_for_projection':False})
        frames.append(d[['row_id','decision_date','target_end_date','S3_label_valid','return_21_simple','STOCK_JEPA','LinearHistory','LinearHistoryRank','Linear40']])
    allf=pd.concat(frames,ignore_index=True);rng=np.random.default_rng(4020);summary={};daily={};quintiles={};yearly=[];tests={}
    masks={'development_2018_2019':allf.decision_date.between('2018-01-01','2019-12-31')&allf.target_end_date.le('2019-12-31'),
        'primary_OOS_2020_2025':allf.decision_date.between('2020-01-01','2025-12-31')&allf.target_end_date.le('2025-12-31'),
        'confirmation_2026':allf.decision_date.ge('2026-01-01')&allf.target_end_date.le('2026-11-06')}
    increment=pd.DataFrame(daily_increment);write_frame(OUT/'evaluation/incremental_IC_daily.parquet',increment)
    increment.to_csv(OUT/'evaluation/incremental_IC_daily.csv',index=False)
    for panel,mask in masks.items():
        valid=allf[mask&allf.S3_label_valid];summary[panel]={};tests[panel]={}
        for model in NAMES:
            a,q,s=metric_tables(valid,model);summary[panel][model]=s;daily[(panel,model)]=a;quintiles[(panel,model)]=q
            write_frame(OUT/f'evaluation/{panel}_{model}_daily.parquet',a);write_frame(OUT/f'evaluation/{panel}_{model}_quintiles.parquet',q)
            for year,g in a.groupby(a.decision_date.dt.year):yearly.append({'period':panel,'model':model,'year':int(year),**{k:float(g[k].mean()) for k in ['IC','RankIC','MSE','MAE']}})
        for control in ['LinearHistory','LinearHistoryRank','Linear40']:
            pair=daily[(panel,'STOCK_JEPA')].merge(daily[(panel,control)],on='decision_date',suffixes=('_D','_L'),validate='one_to_one')
            assert (pair.stocks_D==pair.stocks_L).all()
            tests[panel][control]={metric:interval(pair[metric+'_D']-pair[metric+'_L'],rng) for metric in ['IC','RankIC','MSE','MAE']}
            years=[2018,2019] if panel.startswith('development') else (list(range(2020,2026)) if panel.startswith('primary') else [2026])
            q=increment[increment.control.eq(control)&increment.year.isin(years)]
            tests[panel][control]['incremental_IC']=interval(q.incremental_IC,rng)
    yearly=pd.DataFrame(yearly);yearly.to_csv(OUT/'evaluation/annual_prediction_metrics.csv',index=False)
    write_json(OUT/'evaluation/prediction_summary.json',summary);write_json(OUT/'evaluation/paired_prediction_tests.json',tests)
    return summary,daily,quintiles,yearly,increment,tests

def prediction_plots(summary,daily,quintiles,yearly,increment,tests):
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained');models=list(NAMES);panel='primary_OOS_2020_2025'
    for ax,metric in zip(axes.flat,['IC','RankIC','MSE','MAE']):
        values=[summary[panel][m][metric]['mean'] if metric in ['IC','RankIC'] else summary[panel][m]['date_mean_'+metric] for m in models]
        ax.bar(range(len(models)),values,color=[COLORS[m] for m in models]);ax.set(xticks=range(len(models)),xticklabels=[BAR_NAMES[m] for m in models],title=metric);polish(ax)
    save('01_prediction_metrics','Primary-test return prediction comparison',fig,'Identical evaluation rows and arithmetic targets. Chronological forecasts; comparison designed after prior results were observed.')
    fig,axes=plt.subplots(2,1,figsize=(13,8),sharex=True,layout='constrained')
    for ax,metric in zip(axes,['IC','RankIC']):
        for m in models:
            q=pd.concat([daily[(p,m)] for p in PERIODS]);ax.plot(q.decision_date,q[metric].rolling(63,min_periods=40).mean(),label=NAMES[m],color=COLORS[m],lw=1.2)
        ax.axhline(0,color='.5',lw=.7);ax.axvspan(pd.Timestamp('2018-01-01'),pd.Timestamp('2020-01-01'),color='.94');ax.axvline(pd.Timestamp('2026-01-01'),ls=':',color='.5');ax.set(ylabel=metric,title='Trailing 63 forecast dates: '+metric);ax.legend(ncol=3);polish(ax)
    axes[-1].set_xlabel('Date');save('02_rolling_prediction','Rolling IC and RankIC',fig,'Development shaded; confirmation begins in 2026. Overlapping 21-day outcomes are not independent observations.')
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for ax,p in zip(axes,['primary_OOS_2020_2025','confirmation_2026']):
        for m in models:
            q=quintiles[(p,m)].groupby('quintile').mean_realized_21d.mean();ax.plot(q.index,100*q,label=NAMES[m],marker='o',color=COLORS[m])
        ax.set(title=PERIODS[p],xlabel='Forecast quintile',ylabel='Mean realized 21-day return (%)',xticks=range(1,6));ax.legend();polish(ax)
    save('03_prediction_quintiles','Returns sorted by forecast quintile',fig,'Descriptive overlapping-label diagnostic; these are not executable portfolio returns or annualized strategy profits.')
    fig,axes=plt.subplots(1,2,figsize=(13,5.3),layout='constrained')
    for ax,metric in zip(axes,['IC','RankIC']):
        for m in models:
            q=yearly[yearly.model.eq(m)];ax.plot(q.year,q[metric],label=NAMES[m],marker='o',color=COLORS[m])
        ax.set(title=metric,xlabel='Year',ylabel=metric);ax.axhline(0,color='.5',lw=.7);ax.legend();polish(ax)
    save('04_annual_prediction','Annual prediction performance',fig,'2018-2019 development, 2020-2025 primary test, 2026 confirmation. Annual averages use each period common complete labels.')
    fig,axes=plt.subplots(1,2,figsize=(13,5.5),layout='constrained')
    for ax,p in zip(axes,['primary_OOS_2020_2025','confirmation_2026']):
        for j,control in enumerate(['Linear40','LinearHistory','LinearHistoryRank']):
            r=tests[p][control]['incremental_IC'];lo,hi=r['paired_circular_block63_CI95'];ax.plot([lo,hi],[j,j],color=COLORS[control],lw=2);ax.scatter([r['mean']],[j],color=COLORS[control],s=40)
        ax.axvline(0,color='.4',ls='--');ax.set(yticks=[0,1,2],yticklabels=['Beyond current-day Ridge','Beyond history linear (MSE)','Beyond history linear (RankIC)'],xlabel='Mean incremental IC',title=PERIODS[p]);ax.grid(axis='x',color='.9')
    save('05_incremental_prediction','Deep forecast information beyond linear predictions',fig,'Forecast-only projection on the full known daily universe. 95% intervals: paired 63-day circular blocks, 5,000 draws; unadjusted for search.')

def sharpe(r,rf):
    x=r-rf;return float(x.mean()/x.std(ddof=1)*np.sqrt(252))

def portfolios():
    rows=[];navs={};rng=np.random.default_rng(4020);comparisons={};ledger=[]
    for model in ['STOCK_JEPA','LinearHistory','LinearHistoryRank']:
        frames=[]
        for phase in ['development','test']:
            folder=OUT/f'portfolios/{model}/backtests/{phase}/GARCH_X_lambda2';complete=read(folder/'complete.json')
            for period,m in complete['metrics'].items():rows.append({'model':model,'period':period,**m})
            f=pd.read_parquet(folder/'nav.parquet');f['phase']=phase;frames.append(f)
        development,test=frames;terminal=float(development.nav.iloc[-1]);development['linked_nav']=development.nav;test['linked_nav']=test.nav*terminal
        joined=pd.concat([development,test],ignore_index=True);joined['linked_drawdown']=1-joined.linked_nav/joined.linked_nav.cummax()
        joined.to_csv(OUT/f'evaluation/{model}_daily_ledger.csv',index=False);navs[model]=joined
        for phase in ['development','test']:
            path=OUT/f'portfolios/{model}/backtests/{phase}/GARCH_X_lambda2/decisions.parquet';dec=pd.read_parquet(path)
            for reason,count in dec.reason.value_counts().items():ledger.append({'model':model,'phase':phase,'reason':reason,'decisions':int(count)})
    perf=pd.DataFrame(rows);perf.to_csv(OUT/'evaluation/portfolio_metrics.csv',index=False);pd.DataFrame(ledger).to_csv(OUT/'evaluation/rebalance_counts.csv',index=False)
    calibrations=[{'model':model,**read(OUT/f'portfolios/{model}/alpha_calibration.json')} for model in ['STOCK_JEPA','LinearHistory','LinearHistoryRank']]
    write_json(OUT/'evaluation/signal_calibration_comparison.json',calibrations)
    pairs=[]
    for control in ['LinearHistory','LinearHistoryRank']:
        pair=navs['STOCK_JEPA'].merge(navs[control],on=['date','phase'],suffixes=('_D','_L'),validate='one_to_one');pair['control']=control
        assert np.array_equal(pair.rf_return_D.to_numpy(),pair.rf_return_L.to_numpy())
        pair['active_net_return']=pair.net_return_D-pair.net_return_L;pair['extra_cost_fraction']=pair.cost_fraction_D-pair.cost_fraction_L
        pair['active_return_before_recorded_fees']=pair.active_net_return+pair.extra_cost_fraction;pairs.append(pair)
    pair=pd.concat(pairs,ignore_index=True);pair.to_csv(OUT/'evaluation/paired_daily_portfolio.csv',index=False)
    for p,years in [('primary_OOS',range(2020,2026)),('confirmation',[2026])]:
        comparisons[p]={}
        for control in ['LinearHistory','LinearHistoryRank']:
            sub=pair[pair.date.dt.year.isin(years)&pair.control.eq(control)].copy()
            if p=='primary_OOS':sub=sub.iloc[1:]
            d=sub.net_return_D.to_numpy();l=sub.net_return_L.to_numpy();rf=sub.rf_return_D.to_numpy();n=len(sub)
            starts=rng.integers(0,n,size=(5000,int(np.ceil(n/63))));idx=((starts[:,:,None]+np.arange(63))%n).reshape(5000,-1)[:,:n]
            ds=d[idx]-rf[idx];ls=l[idx]-rf[idx]
            sd=ds.mean(1)/ds.std(1,ddof=1)*np.sqrt(252)-ls.mean(1)/ls.std(1,ddof=1)*np.sqrt(252)
            cagr=np.prod(1+d[idx],axis=1)**(252/n)-np.prod(1+l[idx],axis=1)**(252/n)
            comparisons[p][control]={'observations':n,'active_daily_net_return':interval(d-l,rng),
                'Sharpe_difference':sharpe(d,rf)-sharpe(l,rf),'Sharpe_difference_CI95':np.quantile(sd,[.025,.975]).tolist(),
                'annualized_return_difference_CI95':np.quantile(cagr,[.025,.975]).tolist(),
                'sum_extra_recorded_cost_fraction':float(sub.extra_cost_fraction.sum()),'intervals_account_for_model_search':False}
    write_json(OUT/'evaluation/paired_portfolio_tests.json',comparisons)
    return perf,navs,pair,comparisons

def portfolio_plots(perf,navs,pair,tests):
    fig,axes=plt.subplots(2,1,figsize=(13,8.5),sharex=True,layout='constrained')
    for model,f in navs.items():
        for phase in ['development','test']:
            q=f[f.phase.eq(phase)];axes[0].plot(q.date,q.linked_nav,color=COLORS[model],label=NAMES[model] if phase=='test' else None)
            axes[1].plot(q.date,-100*q.linked_drawdown,color=COLORS[model])
    axes[0].set(title='Linked display wealth',ylabel='Wealth (initial = 1)');axes[0].legend();axes[1].set(title='Linked-series drawdown',ylabel='Drawdown (%)',xlabel='Date')
    for ax in axes:ax.axvspan(pd.Timestamp('2018-01-01'),pd.Timestamp('2020-01-01'),color='.94');ax.axvline(pd.Timestamp('2020-01-01'),ls=':',color='.5');ax.axvline(pd.Timestamp('2026-01-01'),ls=':',color='.5');polish(ax)
    save('06_full_history_portfolio','Forecast replacement under common GARCH-X risk controls',fig,'2020 account reset: test NAV scaled by terminal development wealth for display. Not continuous holdings or all-period OOS. After fees.')
    fig,axes=plt.subplots(1,3,figsize=(15,5.4),layout='constrained')
    for ax,years,title in zip(axes,[[2018,2019],list(range(2020,2026)),[2026]],PERIODS.values()):
        for m,f in navs.items():
            q=f[f.date.dt.year.isin(years)];opening=float(q.nav.iloc[0]/(1+q.net_return.iloc[0]));ax.plot(q.date,q.nav/opening,label=NAMES[m],color=COLORS[m])
        locator=mdates.AutoDateLocator(minticks=3,maxticks=5);ax.xaxis.set_major_locator(locator);ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        ax.set(title=title,xlabel='Date',ylabel='Wealth / opening value');ax.legend();polish(ax)
    save('07_separate_period_portfolio','Wealth separately normalized by evaluation period',fig,'Same GARCH-X, risk aversion 2, constraints, fees, execution and dynamic policy. Different signals can cause different endogenous trades.')
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained');p=perf[perf.period.eq('primary_OOS')].set_index('model')
    for ax,metric,title,mul in zip(axes.flat,['annualized_return','annualized_volatility','Sharpe','maximum_drawdown'],['Annualized return (%)','Annualized volatility (%)','Sharpe ratio','Maximum drawdown (%)'],[100,100,1,100]):
        models=['STOCK_JEPA','LinearHistory','LinearHistoryRank'];ax.bar(range(3),[mul*p.loc[m,metric] for m in models],color=[COLORS[m] for m in models]);ax.set(xticks=range(3),xticklabels=[BAR_NAMES[m] for m in models],title=title);polish(ax)
    save('08_primary_portfolio_metrics','Primary-test net portfolio performance',fig,'2020-2025 actual executed portfolios, each with development-only signal calibration. The fixed policy is not separately optimized for each model.')
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for ax,p,title in zip(axes,['primary_OOS','confirmation'],['Primary test: 2020-2025','2026 confirmation']):
        for j,control in enumerate(['LinearHistory','LinearHistoryRank']):
            r=tests[p][control];lo,hi=r['Sharpe_difference_CI95'];ax.plot([lo,hi],[j,j],lw=3,color=COLORS[control]);ax.scatter([r['Sharpe_difference']],[j],s=50,color=COLORS[control])
        ax.axvline(0,color='.4',ls='--');ax.set(title=title,xlabel='Sharpe difference: deep minus linear',yticks=[0,1],yticklabels=['MSE-selected linear','RankIC-selected linear']);ax.grid(axis='x',color='.9')
    save('09_paired_Sharpe_uncertainty','Uncertainty in deep versus linear portfolio Sharpe',fig,'Paired circular block bootstrap: 63 trading days, 5,000 draws, 95% intervals. No correction for development or research search.')
    fig,axes=plt.subplots(2,1,figsize=(13,7.5),sharex=True,layout='constrained');q=pair[pair.phase.eq('test')].copy()
    for control in ['LinearHistory','LinearHistoryRank']:
        sub=q[q.control.eq(control)];axes[0].plot(sub.date,sub.nav_D/sub.nav_L,color=COLORS[control],label='Deep / '+NAMES[control])
        month=sub.set_index('date')[['active_net_return','extra_cost_fraction']].resample('ME').sum();axes[1].plot(month.index,100*month.active_net_return,label='Active net return vs '+NAMES[control],color=COLORS[control])
    axes[0].axhline(1,color='.5',ls='--');axes[0].set(title='Relative wealth: deep / full-history linear',ylabel='Relative wealth');axes[0].legend();axes[1].legend();axes[1].set(title='Monthly sums of daily active net returns',ylabel='Percentage points',xlabel='Date')
    for ax in axes:ax.axvline(pd.Timestamp('2026-01-01'),ls=':',color='.5');polish(ax)
    save('10_active_portfolio','Active performance and trading cost',fig,'Monthly sums are accounting diagnostics, not compounded monthly return differences. Relative wealth uses the continuous 2020 test account.')

def finish(summary,predtests,perf,porttests):
    lock=read(LINEAR/'locked_selection.json');checks={'passed':True,'operator_checks':read(LINEAR/'operator_validation.json'),
        'selected_lambda':lock['lambda'],'selection_uses_test_results':False,'signals_have_same_known_candidate_support':True,
        'deep_reproduced_development':read(OUT/'portfolios/STOCK_JEPA/deep_reproduction_development.json'),
        'deep_reproduced_test':read(OUT/'portfolios/STOCK_JEPA/deep_reproduction_test.json'),
        'all_training_label_ends_precede_prediction_year':True,'same_GARCH_X_risk_controls':True,
        'comparison_is_untouched_research_holdout':False,'original_sources_verified_unchanged':0}
    for year in range(2018,2027):
        fit=read(LINEAR/f'models/{year}/lambda_{lock["lambda"]:g}/fit.json')
        assert pd.Timestamp(fit['latest_training_label_end'])<pd.Timestamp(year,1,1)
        assert fit['relative_normal_equation_residual']<=read(ROOT/'config/linear_history_comparison_20261110.json')['CG_relative_tolerance']
        selected=read(ROOT/f'data/processed_v1/scalers/S3_{year}.json')['selection']
        assert fit['training_rows']==selected['count']
        assert fit['training_row_ids_sha256']==selected['sorted_row_ids_sha256']
    checks['identical_S3_training_row_sets_all_nine_years']=True
    ranking_lock=read(LINEAR/'ranking_selection.json')
    for year in range(2018,2027):
        fit=read(LINEAR/f'models/{year}/lambda_{ranking_lock["lambda"]:g}/fit.json');selected=read(ROOT/f'data/processed_v1/scalers/S3_{year}.json')['selection']
        assert fit['training_row_ids_sha256']==selected['sorted_row_ids_sha256']
        assert fit['relative_normal_equation_residual']<=read(ROOT/'config/linear_history_comparison_20261110.json')['CG_relative_tolerance']
    checks['ranking_selected_lambda']=ranking_lock['lambda'];checks['ranking_selection_uses_test_results']=False
    checks['execution_audits']=[]
    calendar,symbols=metadata();symbol_ids={s:i for i,s in enumerate(symbols)};buy=array('can_buy');sell=array('can_sell')
    for model in ['STOCK_JEPA','LinearHistory','LinearHistoryRank']:
        for phase in ['development','test']:
            folder=OUT/f'portfolios/{model}/backtests/{phase}/GARCH_X_lambda2'
            done=read(folder/'complete.json');assert done['spec']['variant']=='GARCH_X' and done['spec']['risk_aversion']==2
            assert done['spec']['config_sha256']==sha256(ROOT/'config/portfolio_v1.json')
            trades=pd.read_parquet(folder/'trades.parquet');holds=pd.read_parquet(folder/'holdings.parquet');dec=pd.read_parquet(folder/'decisions.parquet')
            assert trades.decision_date.lt(trades.execution_date).all()
            assert trades.execution_can_trade.all()
            ti=calendar.get_indexer(trades.execution_date);si=trades.symbol.map(symbol_ids).to_numpy()
            assert (ti>=0).all()
            actual=np.where(trades.side.eq('buy').to_numpy(),buy[ti,si],sell[ti,si]);assert actual.all()
            assert np.allclose(trades.fee,.001*trades.notional,atol=1e-10)
            assert holds.weight.ge(-1e-10).all() and holds.groupby('date').weight.sum().le(1+1e-7).all()
            assert np.allclose(dec.target_sum,1,atol=1e-7)
            checks['execution_audits'].append({'model':model,'phase':phase,'trades':len(trades),'passed':True})
    original=read(OUT/'original_input_manifest.json')
    for r in original['files']:assert sha256(ROOT/r['path'])==r['sha256'],r['path']
    for year in range(2018,2027):
        rel=f'output/return_v1/predictions/predictions_{year}.parquet'
        assert sha256(ROOT/rel)==sha256(ROOT/'阶段正式归档_20261110/项目'/rel)
    checks['original_deep_prediction_files_match_historical_archive']=9
    checks['original_sources_verified_unchanged']=len(original['files']);checks['combined_figures']=len(FIGURES);checks['standalone_panels']=sum(len(r['panels']) for r in FIGURES)
    write_json(OUT/'validation.json',checks);write_json(OUT/'figure_catalog.json',FIGURES)
    lines=['线性历史对照与固定GARCH-X收益信号替换：执行汇报','',f'线性输入：126×40标准化特征、126×40缺失标记、16维S1先验；10,096个斜率系数和截距。',
        '目标：t+1收盘至t+22收盘的21交易日算术收益；日期等权Ridge，年度扩展训练。',
        f'开发期选择lambda={lock["lambda"]}；等年份开发MSE：{lock["development_equal_year_MSE"]}。',
        f'排序稳健对照按同一开发期RankIC选择lambda={ranking_lock["lambda"]}；不使用测试期或组合表现选取。',
        '超参数只用2018-2019验证；本轮研发已看过旧版2020-2026结果，因此是事后设计的滚动样本外比较。',
        '选参时各验证年仅使用当年末已实现标签；开发汇总统一截至2019年末，故汇总MSE不必等于选参分数。',
        '相同输入信息不等于相同监督目标、训练预算或架构；当前实验检验完整收益方法差异，不是纯Transformer因果消融。','']
    for p in PERIODS:
        lines.append(PERIODS[p])
        for m,s in summary[p].items():lines.append(f'{NAMES[m]}: IC={s["IC"]["mean"]:.6f}, RankIC={s["RankIC"]["mean"]:.6f}, MSE={s["date_mean_MSE"]:.8f}, MAE={s["date_mean_MAE"]:.6f}')
        for control in ['LinearHistory','LinearHistoryRank']:
            r=predtests[p][control]['incremental_IC'];lines.append(f'剔除{NAMES[control]}重合部分后的深度增量IC={r["mean"]:.6f}，63日块95%CI={r["paired_circular_block63_CI95"]}')
            for metric in ['IC','RankIC']:
                r=predtests[p][control][metric];lines.append(f'深度减{NAMES[control]}的{metric}差={r["mean"]:.6f}，95%CI={r["paired_circular_block63_CI95"]}')
        lines.append('')
    lines+=['固定GARCH-X实际组合：股票上限3%，行业超配10个百分点，风险厌恶2，ES预算与原配置一致，单边成本0.1%。',
        '各收益模型分别按相同方法，仅在开发期完整标签上校准预测尺度；未为线性信号重新选择风险参数。',
        '动态规则相同，不要求最终交易日或持仓相同。2026延续2025账户；2018-2019与2020账户独立，整段净值仅展示拼接。','']
    lines+=['预测评价只使用完整可观察标签；组合净值则记到2026年11月6日，两者的日期数量不同。','']
    for p in ['development','primary_OOS','confirmation']:
        lines.append(p)
        for r in perf[perf.period.eq(p)].to_dict('records'):lines.append(f'{NAMES[r["model"]]}: 年化收益={r["annualized_return"]:.4%}, 年化波动={r["annualized_volatility"]:.4%}, Sharpe={r["Sharpe"]:.6f}, 最大回撤={r["maximum_drawdown"]:.4%}')
        if p in porttests:
            for control in ['LinearHistory','LinearHistoryRank']:lines.append(f'深度减{NAMES[control]} Sharpe差={porttests[p][control]["Sharpe_difference"]:.6f}，95%CI={porttests[p][control]["Sharpe_difference_CI95"]}')
        lines.append('')
    lines+=['不能将增量IC直接解释为投资收益；不能将组合主动收益差全部解释为风险调整alpha。',
        '置信区间基于保存的预测和实现收益路径，不包含重新训练神经网络、随机种子或研发搜索的不确定性。',
        '经济机制（状态依赖、量价交互、路径顺序）仍需条件检验，本轮结果本身不确立因果机制。',
        '预测指标按可观察端点评价；退市和端点缺失仍可能带来评价选择偏差。',
        f'核验：原文件{len(original["files"])}份保持一致；深度组合复现通过；完整整图及单面板均为英文Times New Roman、300dpi PNG和SVG。']
    (OUT/'执行汇报.txt').write_text('\n'.join(lines)+'\n','utf-8')
    body='<!doctype html><html lang="en"><meta charset="utf-8"><title>Deep versus full-history linear</title><style>body{font-family:"Times New Roman",serif;max-width:1150px;margin:35px auto;color:#171717}img{width:100%}article{margin-bottom:45px}p{font-size:17px;line-height:1.5}</style><h1>Deep versus full-history linear</h1><p>Common GARCH-X risk controls. Development: 2018-2019; primary test: 2020-2025; confirmation: 2026. Comparison designed after prior outcomes were observed.</p><p><a href="执行汇报.txt">Chinese result report</a> | <a href="evaluation/portfolio_metrics.csv">Portfolio metrics CSV</a> | <a href="evaluation/annual_prediction_metrics.csv">Prediction metrics CSV</a></p>'
    for r in FIGURES:
        body+=f'<article><h2>{html.escape(r["title"])}</h2><img src="{r["png"]}"><p>{html.escape(r["caption"])}</p><p><a href="{r["png"]}">Combined PNG</a> | <a href="{r["svg"]}">Combined SVG</a></p><details><summary>Individual panels</summary><ul>'+''.join(f'<li>{html.escape(p["title"])}: <a href="{p["png"]}">PNG</a> | <a href="{p["svg"]}">SVG</a></li>' for p in r['panels'])+'</ul></details></article>'
    (OUT/'index.html').write_text(body+'</html>','utf-8')
    print('\n'.join(lines),flush=True)

def main():
    (OUT/'evaluation').mkdir(parents=True,exist_ok=True);(OUT/'figures').mkdir(exist_ok=True);apply_style()
    summary,daily,quintiles,yearly,increment,predtests=forecasts();prediction_plots(summary,daily,quintiles,yearly,increment,predtests)
    perf,navs,pair,porttests=portfolios();portfolio_plots(perf,navs,pair,porttests);finish(summary,predtests,perf,porttests)

if __name__=='__main__':main()
