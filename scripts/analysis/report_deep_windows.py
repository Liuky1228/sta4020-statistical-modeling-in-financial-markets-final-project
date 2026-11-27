"""Evaluate fixed-budget rolling deep histories and publish a versioned figure atlas."""
import os,sys,json,html,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts'))
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'output/.matplotlib_report'))
import numpy as np
import pandas as pd
from return_model.evaluate import metric_tables,hac_mean_test
from preprocessing.core import write_json,sha256
from figure_style import apply_style,save_figure,polish
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
OUT=ROOT/'output/deep_window_comparison_20261110'
MODELS=['Expanding','Rolling8','Rolling5']
NAMES={'Expanding':'Expanding history','Rolling8':'8-year rolling','Rolling5':'5-year rolling'}
COLORS={'Expanding':'#6856A0','Rolling8':'#148570','Rolling5':'#B27B34'}
PERIODS={'development':'Development: 2018-2019','primary_OOS':'Primary test: 2020-2025','confirmation':'2026 confirmation'}
FIGURES=[]

def read(p):return json.loads(Path(p).read_text('utf-8'))
def csv(frame,name):
    p=OUT/'evaluation'/name;p.parent.mkdir(parents=True,exist_ok=True);frame.to_csv(p,index=False)
def save(fid,title,fig,note):
    fig.suptitle(title,fontsize=16,y=.985);fig.text(.025,.015,note,fontsize=9,va='bottom')
    if fig.get_layout_engine():fig.get_layout_engine().set(rect=(0,.11,1,.78))
    audit=save_figure(fig,OUT/'figures'/fid,panel_context=title,panel_directory=OUT/'single_figures'/fid)
    FIGURES.append({'id':fid,'title':title,'caption':note,'png':'figures/'+fid+'.png','svg':'figures/'+fid+'.svg',
        'panels':[{'title':p['panel_title'],'png':str(Path(p['prefix']).with_suffix('.png').relative_to(OUT)),
        'svg':str(Path(p['prefix']).with_suffix('.svg').relative_to(OUT))} for p in audit['panels']]});plt.close(fig)

def block_indices(n,rng,draws=5000):
    starts=rng.integers(0,n,size=(draws,int(np.ceil(n/63))))
    return ((starts[:,:,None]+np.arange(63))%n).reshape(draws,-1)[:,:n]
def interval(x,rng):
    x=np.asarray(x,float);idx=block_indices(len(x),rng)
    return {'mean':float(x.mean()),'HAC21':hac_mean_test(x,21),'HAC63':hac_mean_test(x,63),
        'CI95_paired_circular_block63':np.quantile(x[idx].mean(1),[.025,.975]).tolist()}

def compute_forecasts():
    records=[];quintiles=[];annual=[];windows=[]
    reference={r['prediction_year']:r for r in read(ROOT/'data/processed_v1/splits/annual_manifest.json')['annual']}
    for year in range(2018,2027):
        phase='development' if year<2020 else 'primary_OOS' if year<2026 else 'confirmation'
        end='2019-12-31' if year<2020 else '2025-12-31' if year<2026 else '2026-11-06'
        base=pd.read_parquet(ROOT/f'output/return_v1/predictions/predictions_{year}.parquet')
        mask=base.S3_label_valid&base.target_end_date.le(end)
        for model in MODELS:
            frame=base if model=='Expanding' else pd.read_parquet(OUT/f'returns/{model}/predictions/predictions_{year}.parquet')
            assert frame.row_id.equals(base.row_id) and frame.S3_label_valid.equals(base.S3_label_valid)
            assert frame.return_21_simple.equals(base.return_21_simple) and frame.target_end_date.equals(base.target_end_date)
            d,q,s=metric_tables(frame.loc[mask],'predicted_return_21_simple');d['model']=model;d['period']=phase;q['model']=model;q['period']=phase
            records.append(d);quintiles.append(q);annual.append({'model':model,'period':phase,'year':year,'dates':len(d),
                'IC':float(d.IC.mean()),'RankIC':float(d.RankIC.mean()),'MSE':float(d.MSE.mean()),'MAE':float(d.MAE.mean())})
            if model!='Expanding':
                w=read(OUT/f'returns/{model}/models/{year}/window_manifest.json')
            else:w={'origin_lower_bound':'2012-01-01','fit_cutoff':reference[year]['S2']['fit_cutoff'],**{s:reference[year][s] for s in ['S2','S3']}}
            for stage in ['S2','S3']:
                windows.append({'model':model,'prediction_year':year,'stage':stage,'intended_origin_start':w['origin_lower_bound'],
                    'fit_cutoff':w['fit_cutoff'],**w[stage]})
        del base,frame
    daily=pd.concat(records,ignore_index=True);q=pd.concat(quintiles,ignore_index=True);annual=pd.DataFrame(annual);windows=pd.DataFrame(windows)
    csv(daily,'daily_prediction_metrics.csv');csv(q,'daily_prediction_quintiles.csv');csv(annual,'annual_prediction_metrics.csv');csv(windows,'annual_training_windows.csv')
    summary={};tests={};rng=np.random.default_rng(4020)
    for phase in PERIODS:
        summary[phase]={};tests[phase]={}
        for model in MODELS:
            d=daily[daily.period.eq(phase)&daily.model.eq(model)]
            summary[phase][model]={'dates':len(d),'samples':int(d.stocks.sum()),'IC':hac_mean_test(d.IC,21),
                'RankIC':hac_mean_test(d.RankIC,21),'date_mean_MSE':float(d.MSE.mean()),'date_mean_MAE':float(d.MAE.mean())}
        base=daily[daily.period.eq(phase)&daily.model.eq('Expanding')]
        for model in MODELS[1:]:
            pair=base.merge(daily[daily.period.eq(phase)&daily.model.eq(model)],on='decision_date',suffixes=('_B','_W'),validate='one_to_one')
            assert (pair.stocks_B==pair.stocks_W).all()
            tests[phase][model]={m:interval(pair[m+'_W']-pair[m+'_B'],rng) for m in ['IC','RankIC','MSE','MAE']}
        a=daily[daily.period.eq(phase)&daily.model.eq('Rolling8')];b=daily[daily.period.eq(phase)&daily.model.eq('Rolling5')]
        pair=a.merge(b,on='decision_date',suffixes=('_8','_5'),validate='one_to_one')
        tests[phase]['Rolling5_minus_Rolling8']={m:interval(pair[m+'_5']-pair[m+'_8'],rng) for m in ['IC','RankIC','MSE','MAE']}
    write_json(OUT/'evaluation/prediction_summary.json',summary);write_json(OUT/'evaluation/paired_prediction_tests.json',tests)
    return summary,tests,daily,q,annual,windows

def compute_portfolios():
    rows=[];navs={};counts=[];cal=[];rng=np.random.default_rng(4020);tests={}
    for model in MODELS:
        folder=OUT/'portfolios'/model;frames=[];cal.append({'model':model,**read(folder/'alpha_calibration.json')})
        for phase in ['development','test']:
            p=folder/f'backtests/{phase}/GARCH_X_lambda2';complete=read(p/'complete.json')
            for period,m in complete['metrics'].items():rows.append({'model':model,'period':period,**m})
            f=pd.read_parquet(p/'nav.parquet');f['phase']=phase
            f['linked_nav']=f.nav if phase=='development' else f.nav*float(frames[0].nav.iloc[-1]);frames.append(f)
            dec=pd.read_parquet(p/'decisions.parquet')
            for reason,n in dec.reason.value_counts().items():counts.append({'model':model,'phase':phase,'reason':reason,'decisions':int(n)})
        allf=pd.concat(frames,ignore_index=True);allf['linked_drawdown']=1-allf.linked_nav/allf.linked_nav.cummax()
        navs[model]=allf;csv(allf,model+'_daily_ledger.csv')
    perf=pd.DataFrame(rows);counts=pd.DataFrame(counts);csv(perf,'portfolio_metrics.csv');csv(counts,'rebalance_counts.csv');write_json(OUT/'evaluation/signal_calibrations.json',cal)
    for phase,years in [('primary_OOS',range(2020,2026)),('confirmation',[2026])]:
        tests[phase]={}
        for base_model,model in [('Expanding','Rolling8'),('Expanding','Rolling5'),('Rolling8','Rolling5')]:
            key=model if base_model=='Expanding' else 'Rolling5_minus_Rolling8'
            b=navs[base_model];w=navs[model];pair=b.merge(w,on=['date','phase'],suffixes=('_B','_W'),validate='one_to_one')
            pair=pair[pair.date.dt.year.isin(years)].copy()
            if phase=='primary_OOS':pair=pair.iloc[1:]
            assert np.array_equal(pair.rf_return_B,pair.rf_return_W)
            csv(pair,f'paired_portfolio_{phase}_{key}.csv')
            br=pair.net_return_B.to_numpy();wr=pair.net_return_W.to_numpy();rf=pair.rf_return_B.to_numpy();idx=block_indices(len(pair),rng)
            bx=br[idx]-rf[idx];wx=wr[idx]-rf[idx]
            sharpe=lambda x:float(x.mean()/x.std(ddof=1)*np.sqrt(252))
            sd=(wx.mean(1)/wx.std(1,ddof=1)-bx.mean(1)/bx.std(1,ddof=1))*np.sqrt(252)
            cagr=np.prod(1+wr[idx],axis=1)**(252/len(pair))-np.prod(1+br[idx],axis=1)**(252/len(pair))
            tests[phase][key]={'comparison':model+' minus '+base_model,'observations':len(pair),'daily_active_return':interval(wr-br,rng),
                'Sharpe_difference':sharpe(wr-rf)-sharpe(br-rf),'Sharpe_difference_CI95':np.quantile(sd,[.025,.975]).tolist(),
                'annualized_return_difference':float(np.prod(1+wr)**(252/len(pair))-np.prod(1+br)**(252/len(pair))),
                'annualized_return_difference_CI95':np.quantile(cagr,[.025,.975]).tolist(),'model_search_adjustment':False}
    write_json(OUT/'evaluation/paired_portfolio_tests.json',tests)
    return perf,navs,counts,tests

def date_axis(ax):
    span=ax.get_xlim()[1]-ax.get_xlim()[0]
    loc=mdates.YearLocator(2) if span>4*365 else mdates.MonthLocator(bymonth=[1,7] if span>1.5*365 else [1,4,7,10])
    ax.xaxis.set_major_locator(loc);ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))

def bars(ax,values,title):
    ax.bar(np.arange(3),values,color=[COLORS[m] for m in MODELS]);ax.set(xticks=np.arange(3),xticklabels=[NAMES[m] for m in MODELS],title=title);polish(ax)

def plots(summary,predtests,daily,q,annual,windows,perf,navs,counts,porttests):
    fig,axes=plt.subplots(1,2,figsize=(13,5.4),layout='constrained')
    for ax,model,width in zip(axes,MODELS[1:],[8,5]):
        for year in range(2018,2027):
            start=max(2012,year-width);ax.broken_barh([(start,year-start)],(year-.27,.54),facecolors=COLORS[model]);ax.scatter(year,year,marker='>',color='.2',s=22)
        ax.axvline(2020,ls=':',color='.45');ax.axvline(2026,ls=':',color='.45');ax.set(title=NAMES[model],xlabel='Training-origin calendar year; marker = forecast year',ylabel='Prediction year',yticks=range(2018,2027),xlim=(2011.5,2027));polish(ax)
    save('01_history_design','Annual rolling deep-training histories',fig,'Only S2/S3 roll; S1 stays expanding. Complete labels required before each forecast year. 8-year runs have 6/7 available years in 2018/2019.')
    for phase,fid in [('primary_OOS','02_primary_prediction'),('confirmation','03_confirmation_prediction')]:
        fig,axes=plt.subplots(2,2,figsize=(12.5,8),layout='constrained')
        for ax,metric in zip(axes.flat,['IC','RankIC','MSE','MAE']):
            vals=[summary[phase][m][metric]['mean'] if metric in ['IC','RankIC'] else summary[phase][m]['date_mean_'+metric] for m in MODELS];bars(ax,vals,metric)
        save(fid,PERIODS[phase]+' | return prediction',fig,'Identical candidate rows and complete 21-day arithmetic labels. Date-balanced metrics; annual refits use only matured historical outcomes.')
    fig,axes=plt.subplots(1,2,figsize=(13,5.4),layout='constrained')
    for ax,metric in zip(axes,['IC','RankIC']):
        for model in MODELS:
            sub=annual[annual.model.eq(model)];ax.plot(sub.year,sub[metric],marker='o',label=NAMES[model],color=COLORS[model])
        ax.axhline(0,color='.5',lw=.7);ax.axvspan(2017.6,2019.5,color='.94');ax.axvline(2025.5,color='.5',ls=':');ax.set(title=metric,xlabel='Forecast year',ylabel=metric);ax.legend();polish(ax)
    save('04_annual_prediction','Annual return-prediction diagnostics',fig,'Development shaded; 2026 confirmation separated by a dotted line. Annual means share common complete labels within the evaluation periods.')
    fig,axes=plt.subplots(1,2,figsize=(13,5.5),layout='constrained')
    for ax,phase in zip(axes,['primary_OOS','confirmation']):
        for model in MODELS:
            sub=q[q.period.eq(phase)&q.model.eq(model)].groupby('quintile').mean_realized_21d.mean();ax.plot(sub.index,sub*100,marker='o',label=NAMES[model],color=COLORS[model])
        ax.set(title=PERIODS[phase],xlabel='Forecast quintile',ylabel='Mean realized 21-day return (%)',xticks=range(1,6));ax.legend();polish(ax)
    save('05_forecast_quintiles','Realized returns by forecast quintile',fig,'Overlapping-label diagnostic only; not an executed portfolio, risk-controlled profit, or annualized investment return.')
    fig,axes=plt.subplots(2,1,figsize=(13,8),sharex=True,layout='constrained')
    for model,frame in navs.items():
        for phase in ['development','test']:
            f=frame[frame.phase.eq(phase)];axes[0].plot(f.date,f.linked_nav,label=NAMES[model] if phase=='test' else None,color=COLORS[model]);axes[1].plot(f.date,-f.linked_drawdown*100,color=COLORS[model])
    axes[0].set(title='Linked display wealth',ylabel='Display wealth (initial = 1)');axes[0].legend();axes[1].set(title='Drawdown of the linked display series',ylabel='Drawdown (%)',xlabel='Date')
    for ax in axes:ax.axvspan(pd.Timestamp('2018-01-01'),pd.Timestamp('2020-01-01'),color='.94');ax.axvline(pd.Timestamp('2020-01-01'),color='.4',ls=':');ax.axvline(pd.Timestamp('2026-01-01'),color='.4',ls=':');polish(ax)
    save('06_full_history_wealth','Training-history comparison under fixed GARCH-X',fig,'2020 account reset; test NAV scaled by terminal development wealth for display. Not continuous holdings or all-period OOS. All curves after fees.')
    fig,axes=plt.subplots(1,3,figsize=(15,5.4),layout='constrained')
    for ax,(phase,title),years in zip(axes,PERIODS.items(),[[2018,2019],list(range(2020,2026)),[2026]]):
        for model,frame in navs.items():
            f=frame[frame.date.dt.year.isin(years)];opening=float(f.nav.iloc[0]/(1+f.net_return.iloc[0]));ax.plot(f.date,f.nav/opening,label=NAMES[model],color=COLORS[model])
        ax.set(title=title,xlabel='Date',ylabel='Wealth / opening value');date_axis(ax);ax.legend();polish(ax)
    save('07_separate_period_wealth','Wealth normalized separately for each period',fig,'2026 continues the 2020 test account; rescaling is for comparison only. GARCH-X, constraints, costs and execution rules are unchanged.')
    for phase,fid in [('primary_OOS','08_primary_portfolio'),('confirmation','09_confirmation_portfolio')]:
        fig,axes=plt.subplots(2,2,figsize=(12.5,8),layout='constrained');sub=perf[perf.period.eq(phase)].set_index('model')
        for ax,metric,title,mul in zip(axes.flat,['annualized_return','annualized_volatility','Sharpe','maximum_drawdown'],['Annualized return (%)','Annualized volatility (%)','Sharpe ratio','Maximum drawdown (%)'],[100,100,1,100]):bars(ax,[sub.loc[m,metric]*mul for m in MODELS],title)
        save(fid,PERIODS[phase]+' | executed portfolios',fig,'After fees; common GARCH-X and risk aversion 2. Same development-only calibration rule. Signal-dependent dynamic decision dates may differ.')
    fig,axes=plt.subplots(1,2,figsize=(13,5.4),layout='constrained')
    for ax,phase in zip(axes,['primary_OOS','confirmation']):
        for j,model in enumerate(MODELS[1:]):
            r=porttests[phase][model];lo,hi=r['Sharpe_difference_CI95'];ax.plot([lo,hi],[j,j],lw=3,color=COLORS[model]);ax.scatter(r['Sharpe_difference'],j,color=COLORS[model],s=45)
        ax.axvline(0,color='.5',ls='--');ax.set(title=PERIODS[phase],yticks=[0,1],yticklabels=[NAMES[m] for m in MODELS[1:]],xlabel='Sharpe difference versus expanding history');ax.grid(axis='x',color='.9')
    save('10_paired_uncertainty','Paired uncertainty in portfolio Sharpe differences',fig,'63-trading-day circular block bootstrap, 5,000 draws, 95% intervals. One seed; exploratory comparison after earlier test results were observed.')
    fig,axes=plt.subplots(1,2,figsize=(13,5.4),layout='constrained')
    for ax,stage in zip(axes,['S2','S3']):
        for model in MODELS:
            f=windows[windows.model.eq(model)&windows.stage.eq(stage)];ax.plot(f.prediction_year,f['count']/1e6,marker='o',label=NAMES[model],color=COLORS[model])
        ax.set(title=stage+' eligible training samples',xlabel='Forecast year',ylabel='Stock-date observations (millions)');ax.legend();polish(ax)
    save('11_training_sample_counts','Rolling training pools and fixed update budgets',fig,'Same 1,000 S2 updates and two S3 epochs capped at 1,000 dates each. Equal update budget does not mean equal fractions of each history were used.')
    fig,axes=plt.subplots(1,2,figsize=(13,5.4),layout='constrained')
    for ax,phase in zip(axes,['primary_OOS','confirmation']):
        for j,model in enumerate(MODELS[1:]):
            r=predtests[phase][model]['IC'];lo,hi=r['CI95_paired_circular_block63'];ax.plot([lo,hi],[j,j],lw=3,color=COLORS[model]);ax.scatter(r['mean'],j,color=COLORS[model],s=45)
        ax.axvline(0,color='.5',ls='--');ax.set(title=PERIODS[phase],yticks=[0,1],yticklabels=[NAMES[m] for m in MODELS[1:]],xlabel='Mean IC difference versus expanding history');ax.grid(axis='x',color='.9')
    save('12_paired_IC_uncertainty','Paired uncertainty in forecast IC differences',fig,'Same forecast dates and stock rows. 63-day circular block bootstrap, 5,000 draws; 95% intervals do not correct for model search.')

def finish(summary,predtests,perf,porttests):
    lines=['深度学习训练长度比较：扩展窗口、8年滚动、5年滚动','',
        '本次只滚动S2表征学习与S3收益读出的训练起点；S1金融先验保留原年度扩展版。因此不是整个模型仅能使用5年或8年信息。',
        '每个预测年y：训练样本决策日起点=max(2012-01-01, (y-width)-01-01)，且完整标签终点早于y-01-01。126日上下文及特征预热可早于起点。',
        '标准化只在本窗口S2训练上下文与成熟历史标签估计。训练截止日之前的完整标签才可进入S2未来教师目标或S3监督损失。',
        '126日输入、21日算术收益目标、年度重训、原结构、S2=1轮、S3=2轮、原种子和每轮1000步上限固定。不是每个历史样本都遍历一遍；较短窗口被抽取比例更高。',
        'GARCH-X、风险厌恶2、ES限制、行业/个股限制、成本、交易可执行性、动态触发规则完全固定。信号校准沿用相同开发期规则，各自只拟合2018-2019完整标签。',
        '8年滚动在2018/2019只有6/7年可用历史；2018-2020训练集合与原扩展版相同，核对训练行哈希、标准化和配置后复用。',
        '2018-2019为开发期；2020-2025为主要测试；2026至11月6日为确认期。2020账户重置；跨开发/测试链接曲线仅展示，不是连续持仓或全时段样本外。',
        '此次比较在已查看旧测试表现之后提出；每次训练保持时间隔离，但原测试集已参与研究过程，不能称为未经查看的全新研究留出集。单种子，置信区间未校正多重搜索。','']
    lines.extend(['配对区间重采样交易日路径，没有重复训练模型，因而不包含重新训练和参数估计带来的全部不确定性。',''])
    lines.extend(['组合继续使用原来的复权总收益研究单位和公司行动处理；停牌旧估值、待交收权益以及未上市权利的估值不确定性仍然存在，相关日度标记和终值零估值敏感性保留在账本。没有新增实际交易年初强制调仓规则，也没有改动既有21日与动态触发机制。',''])
    for phase,title in PERIODS.items():
        lines.extend([title,'model, IC, RankIC, MSE, annualized_return, volatility, Sharpe, maximum_drawdown, total_return'])
        observations=int(perf[perf.period.eq(phase)&perf.model.eq('Expanding')].iloc[0].observations)
        lines.append(f'共同完整标签评价日={summary[phase]["Expanding"]["dates"]}；组合净值收益观测数={observations}。标签尚未结束的最近日期不进入预测误差，但其已实现的实际净值保留。')
        for model in MODELS:
            p=summary[phase][model];v=perf[perf.period.eq(phase)&perf.model.eq(model)].iloc[0]
            lines.append(f'{NAMES[model]}: IC={p["IC"]["mean"]:.6f}, RankIC={p["RankIC"]["mean"]:.6f}, MSE={p["date_mean_MSE"]:.7f}; '+', '.join(f'{k}={v[k]:.6f}' for k in ['annualized_return','annualized_volatility','Sharpe','maximum_drawdown','total_return']))
        if phase!='development':
            for model in MODELS[1:]:
                t=porttests[phase][model];ic=predtests[phase][model]['IC'];lines.append(f'{NAMES[model]} vs expanding: ΔIC={ic["mean"]:.6f}, 95%CI={ic["CI95_paired_circular_block63"]}; ΔSharpe={t["Sharpe_difference"]:.6f}, 95%CI={t["Sharpe_difference_CI95"]}; ΔCAGR95%CI={t["annualized_return_difference_CI95"]}')
            t=porttests[phase]['Rolling5_minus_Rolling8'];ic=predtests[phase]['Rolling5_minus_Rolling8']['IC'];lines.append(f'5-year minus 8-year: ΔIC={ic["mean"]:.6f}, 95%CI={ic["CI95_paired_circular_block63"]}; ΔSharpe={t["Sharpe_difference"]:.6f}, 95%CI={t["Sharpe_difference_CI95"]}')
        lines.append('')
    lines.extend(['释义：训练长度改变了保留历史状态、标准化和训练抽样的分布。若滚动窗口更好，可合理猜测旧市场关系造成负迁移；若更差，可合理猜测长历史提供更多状态覆盖与稳定性。单次窗口比较不能证明某个具体经济机制。',
        '比较图和逐日指标在index.html及evaluation；原预测、旧账本及原模型保持不变。本补充为当前训练窗口实验的图表集，其他历史补充继续有效。'])
    (OUT/'训练窗口实验汇报.txt').write_text('\n'.join(lines),'utf-8')
    figure_tables={
        '01':['annual_training_windows.csv'],'02':['prediction_summary.json'],'03':['prediction_summary.json'],
        '04':['annual_prediction_metrics.csv'],'05':['daily_prediction_quintiles.csv'],
        '06':[m+'_daily_ledger.csv' for m in MODELS],'07':[m+'_daily_ledger.csv' for m in MODELS],
        '08':['portfolio_metrics.csv'],'09':['portfolio_metrics.csv'],'10':['paired_portfolio_tests.json'],
        '11':['annual_training_windows.csv'],'12':['paired_prediction_tests.json']}
    for f in FIGURES:f['source_data']=['evaluation/'+name for name in figure_tables[f['id'][:2]]]
    write_json(OUT/'figure_catalog.json',FIGURES)
    sources={'original_source_snapshot':'original_input_manifest.json','experiment_protocol':'fixed_protocol.json',
        'training_windows':'evaluation/annual_training_windows.csv','prediction_metrics':'evaluation/daily_prediction_metrics.csv',
        'portfolio_ledgers':[f'evaluation/{m}_daily_ledger.csv' for m in MODELS],
        'forecast_inputs':['output/return_v1/predictions']+[str((OUT/'returns'/m/'predictions').relative_to(ROOT)) for m in MODELS[1:]]}
    write_json(OUT/'figure_source_provenance.json',{'scope':'current figures for the 20261110 deep training-window experiment; historical figures preserved','sources':sources,'figure_data_hashes':{p.relative_to(OUT).as_posix():sha256(p) for p in sorted((OUT/'evaluation').glob('*')) if p.is_file()}})
    content=['<!doctype html><meta charset="utf-8"><title>Deep Training Windows</title><style>body{font-family:"Times New Roman";max-width:1400px;margin:28px auto;color:#111}img{width:100%;height:auto}table{border-collapse:collapse}td,th{padding:8px;border-bottom:1px solid #bbb}.panels{display:grid;grid-template-columns:1fr 1fr;gap:20px}section{margin:40px 0}a{color:#111}</style>',
        '<h1>Deep Training-History Comparison</h1><p>Expanding history, 8-year rolling and 5-year rolling. Fixed GARCH-X; unchanged allocation and execution policy. Only S2/S3 histories roll; S1 stays expanding.</p>',
        '<p>Development: 2018-2019. Primary test: 2020-2025. Confirmation: 2026 through November 6. Annual chronological isolation; post-hoc research comparison, not an untouched holdout. Single seed.</p>',
        '<p><a href="训练窗口实验汇报.txt">Full findings and methodological notes</a> | <a href="evaluation/portfolio_metrics.csv">Portfolio metrics</a> | <a href="evaluation/prediction_summary.json">Forecast metrics</a> | <a href="evaluation/annual_training_windows.csv">Actual training windows</a> | <a href="figure_source_provenance.json">Source provenance</a></p>']
    for phase,title in PERIODS.items():
        sub=perf[perf.period.eq(phase)][['model','annualized_return','annualized_volatility','Sharpe','maximum_drawdown','total_return']]
        content.extend(['<h2>'+title+'</h2>',sub.to_html(index=False,float_format=lambda v:f'{v:.5f}')])
    for f in FIGURES:
        content.extend(['<section><h2>'+html.escape(f['title'])+'</h2><p>'+html.escape(f['caption'])+'</p>',f'<a href="{f["svg"]}">Editable SVG</a><img src="{f["png"]}"><div class="panels">'])
        for p in f['panels']:content.append(f'<div><h3>{html.escape(p["title"])}</h3><a href="{p["svg"]}">Editable SVG</a><img src="{p["png"]}"></div>')
        content.append('</div><p>Source data: '+' | '.join(f'<a href="{p}">{html.escape(Path(p).name)}</a>' for p in f['source_data'])+'</p></section>')
    (OUT/'index.html').write_text('\n'.join(content),'utf-8')
    write_json(OUT/'report_complete.json',{'complete':True,'combined_figures':len(FIGURES),'standalone_panels':sum(len(f['panels']) for f in FIGURES),
        'new_window_selection_on_test':False,'posthoc_research_comparison':True,'single_seed':True})

def load_cached_results():
    e=OUT/'evaluation'
    navs={m:pd.read_csv(e/(m+'_daily_ledger.csv'),parse_dates=['date']) for m in MODELS}
    return (read(e/'prediction_summary.json'),read(e/'paired_prediction_tests.json'),
        pd.read_csv(e/'daily_prediction_metrics.csv',parse_dates=['decision_date']),pd.read_csv(e/'daily_prediction_quintiles.csv'),
        pd.read_csv(e/'annual_prediction_metrics.csv'),pd.read_csv(e/'annual_training_windows.csv'),
        pd.read_csv(e/'portfolio_metrics.csv'),navs,pd.read_csv(e/'rebalance_counts.csv'),read(e/'paired_portfolio_tests.json'))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--metrics-only',action='store_true');ap.add_argument('--from-cache',action='store_true');args=ap.parse_args()
    if args.from_cache:summary,pt,d,q,annual,w,perf,navs,c,bt=load_cached_results()
    else:
        summary,pt,d,q,annual,w=compute_forecasts();perf,navs,c,bt=compute_portfolios()
    if args.metrics_only:return
    apply_style();plots(summary,pt,d,q,annual,w,perf,navs,c,bt);finish(summary,pt,perf,bt)
    print('Window comparison report complete',len(FIGURES),'combined figures',flush=True)
if __name__=='__main__':main()
