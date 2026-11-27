"""Display saved development and test accounts without implying a continuous ledger."""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from .core import ROOT, OUT, read, write_json, sha256, log

DEST=OUT/'full_history'
MODELS=['Equal_weight','Alpha_only','GARCH','GARCH_X','GJR','GJR_X']
LABELS={'Equal_weight':'等权1/N','Alpha_only':'仅收益信号','GARCH':'GARCH','GARCH_X':'GARCH-X','GJR':'GJR','GJR_X':'GJR-X'}
PERIODS={'development':'开发期2018—2019','primary_OOS':'主要测试2020—2025','confirmation':'2026确认期','full_OOS':'测试与确认2020—2026'}
FIELDS=['observations','total_return','annualized_return','annualized_volatility','Sharpe','maximum_drawdown','annualized_gross_turnover','average_cash_weight']


def metrics(f):
    r=f.net_return.to_numpy(float);rf=f.rf_return.to_numpy(float);n=len(r)
    equity=np.r_[1.,np.cumprod(1+r)];ex=r-rf
    return {'observations':n,'total_return':float(equity[-1]-1),
            'annualized_return':float(equity[-1]**(252/n)-1),
            'annualized_volatility':float(r.std(ddof=1)*np.sqrt(252)),
            'Sharpe':float(ex.mean()/ex.std(ddof=1)*np.sqrt(252)),
            'maximum_drawdown':float((1-equity/np.maximum.accumulate(equity)).max()),
            'annualized_gross_turnover':float(f.turnover_fraction.sum()*252/n),
            'average_cash_weight':float(f.cash_weight.mean())}


def prepare():
    DEST.mkdir(parents=True,exist_ok=True)
    lock=read(OUT/'locked_selection.json');lam=lock['common_risk_aversion'];sources=[];frames={};summary=[];annual=[];checks=[]
    for model in MODELS:
        parts={};saved={}
        for phase in ('development','test'):
            folder=OUT/f'backtests/{phase}/{model}_lambda{lam:g}'
            for name in ('nav.parquet','complete.json'):
                p=folder/name;sources.append({'path':str(p.relative_to(ROOT)),'sha256':sha256(p),'bytes':p.stat().st_size})
            f=pd.read_parquet(folder/'nav.parquet').copy();done=read(folder/'complete.json');saved[phase]=done
            assert done['spec']['risk_aversion']==lam
            assert done['spec']['implementation_sha256']==lock['implementation_sha256']
            assert f.date.is_monotonic_increasing and not f.date.duplicated().any()
            assert np.allclose(np.cumprod(1+f.net_return),f.nav,rtol=1e-10,atol=1e-12)
            checks.append(f'{model}/{phase}: account NAV reconciles to saved daily returns')
            f['phase']=phase;f['stage']=np.where(f.date.dt.year<2020,'开发期',np.where(f.date.dt.year<2026,'主要测试期','2026确认期'))
            f['account_reset']=False;f.loc[f.index[0],'account_reset']=True
            parts[phase]=f
        dev=parts['development'];test=parts['test'];dev['linked_nav']=dev.nav
        test['linked_nav']=float(dev.nav.iloc[-1])*test.nav
        combined=pd.concat([dev,test],ignore_index=True)
        assert combined.date.is_monotonic_increasing and not combined.date.duplicated().any()
        combined['linked_drawdown']=1-combined.linked_nav/combined.linked_nav.cummax()
        assert np.allclose(combined.linked_nav,np.cumprod(1+combined.net_return),rtol=1e-10)
        frames[model]=combined
        for period in PERIODS:
            phase='development' if period=='development' else 'test';base=parts[phase]
            if period=='development':sub=base.iloc[1:]
            elif period=='primary_OOS':sub=base[base.date.dt.year.lt(2026)].iloc[1:]
            elif period=='confirmation':sub=base[base.date.dt.year.eq(2026)]
            else:sub=base.iloc[1:]
            result=metrics(sub);original=saved[phase]['metrics'][period]
            assert all(np.isclose(result[k],original[k],rtol=1e-10,atol=1e-12) for k in FIELDS)
            checks.append(f'{model}/{period}: all eight metrics reconcile to saved backtest')
            first_row=base[base.date.dt.year.isin(sub.date.dt.year.unique())].iloc[0]
            summary.append({'model':model,'模型':LABELS[model],'period':period,'区间':PERIODS[period],
                            '开始日期':str(first_row.date.date()),'结束日期':str(sub.date.iloc[-1].date()),
                            'period_end_NAV':1+result['total_return'],**result})
        for year,group in combined.groupby(combined.date.dt.year):
            use=group.loc[~group.account_reset];result=metrics(use)
            annual.append({'model':model,'模型':LABELS[model],'年份':int(year),'阶段':group.stage.iloc[0],
                           '开始日期':str(group.date.iloc[0].date()),'结束日期':str(group.date.iloc[-1].date()),**result})
        combined.to_csv(DEST/f'{model}_逐日完整账本.csv',index=False,encoding='utf-8-sig',date_format='%Y-%m-%d')
    for model,f in frames.items():assert f.date.equals(frames[MODELS[0]].date)
    checks.append('All six models share the same complete displayed trading-date index')
    summary=pd.DataFrame(summary);annual=pd.DataFrame(annual)
    summary.to_csv(DEST/'分段绩效.csv',index=False,encoding='utf-8-sig')
    annual.to_csv(DEST/'年度绩效.csv',index=False,encoding='utf-8-sig')
    wide=frames[MODELS[0]][['date','stage','account_reset']].copy()
    returns=wide.copy();returns['rf_return']=frames[MODELS[0]].rf_return
    for model,f in frames.items():
        wide[f'{model}_linked_NAV']=f.linked_nav;wide[f'{model}_account_NAV']=f.nav
        returns[model]=f.net_return
    # Group all display NAV columns, then all source account NAV columns.
    wide=wide[['date','stage','account_reset']+[f'{m}_linked_NAV' for m in MODELS]+[f'{m}_account_NAV' for m in MODELS]]
    wide.to_csv(DEST/'逐日净值_全模型.csv',index=False,encoding='utf-8-sig',date_format='%Y-%m-%d')
    returns.to_csv(DEST/'逐日净收益_全模型.csv',index=False,encoding='utf-8-sig',date_format='%Y-%m-%d')
    write_json(DEST/'data.json',{'models':MODELS,'labels':LABELS,'summary':summary.to_dict('records'),'annual':annual.to_dict('records'),
               'daily_NAV':json.loads(wide.to_json(orient='records',date_format='iso',double_precision=15)),
               'daily_returns':json.loads(returns.to_json(orient='records',date_format='iso',double_precision=15))})
    write_json(DEST/'source_manifest.json',{'sources':sources,'locked_selection_sha256':sha256(OUT/'locked_selection.json'),
               'account_reset':'Development and test are independent accounts; test begins at NAV=1 on 2020-01-02.',
               'display_link':'For display only, multiply test NAV by development terminal NAV. No continuity of holdings or reset liquidation costs is assumed.',
               'confirmation':'2026 continues the 2020 test account, without reset.',
               'development':'Development uses settings calibrated/selected on 2018-2019 and is not strict OOS.',
               'tests_changed':False,'return_model_retrained':False,'checks':checks,'passed':len(checks)})
    notes=[
      '完整净值与模型数据说明',
      '覆盖：2018-01-08至2026-11-06。2018年不包含1月8日前日期，2026年不足完整一年。',
      '开发期2018-2019用于训练长度、信号校准和组合参数选择，其绩效不是严格样本外。',
      '主要测试为2020-2025；2026为确认段，连续承接2025年持仓。',
      '四种风险模型统一使用已选定lambda=2；等权与仅收益信号对照补算开发期，未重新选择参数。',
      '2020-01-02测试账户重新从净值1开始，没有把2019年末持仓带入测试。',
      '全时段图仅为收益链式拼接：开发期净值原样保留，测试账户净值乘以开发期末净值。',
      '拼接仅用于展示，不代表一笔资金连续持仓，没有模拟重置时清仓成本。2020账户初次建仓成本仍已扣除。',
      '分阶段图分别用各阶段期初价值归一化；2026期初为2025年最后交易日收盘价值，不抹除2026首日收益。',
      '表中最大回撤按各评价阶段重新计算峰值。全时段图的回撤则按展示拼接序列累计峰值计算。',
      '年化采用252交易日，年化收益为几何年化，Sharpe使用日度净收益减已有无风险代理。',
      '年度收益是对应自然年已观察交易日的累计净收益；2018和2026为不完整年。',
      '逐日收益保留开发/测试账户各自首日零收益以对齐净值；分段绩效不把这两个初始化日计为收益观测。',
      '单边10bp成本已扣除。冻结、无法交易的持仓与未报价退市权利按现有账本处理，后者敏感性分析保留在原回测结果中。',
      '各模型逐日完整账本CSV包含账户净值、拼接净值、净收益、现金、持股数、换手、成本、成交受阻和估值状态。',
      'source_manifest.json记录原始回测文件哈希及本次展示核验；原收益预测和测试结果保持不变。',
    ]
    (DEST/'数据说明.txt').write_text('\n'.join(notes)+'\n',encoding='utf-8')
    return frames,summary,annual


def plots(frames):
    os.environ.setdefault('MPLCONFIGDIR',str(OUT/'.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from figure_style import apply_style,save_figure,LABELS as FIG_LABELS
    apply_style()
    colors={'Equal_weight':'#888888','Alpha_only':'#9c6d22','GARCH':'#111111','GARCH_X':'#6c61a6','GJR':'#148568','GJR_X':'#db6c22'}
    styles={'Equal_weight':'-','Alpha_only':'-','GARCH':'-','GARCH_X':'-','GJR':'--','GJR_X':'-.'}
    def draw(ax,f,model,x='date',y='linked_nav',label=True):
        return ax.plot(f[x],f[y],color=colors[model],ls=styles[model],lw=1.9 if model=='GARCH_X' else 1.25,
                       label=FIG_LABELS[model]+(' (development selected)' if model=='GARCH_X' else '') if label else None)[0]
    left=frames[MODELS[0]].date.iloc[0];right=frames[MODELS[0]].date.iloc[-1]
    fig,axes=plt.subplots(2,1,figsize=(15.5,9),sharex=True,gridspec_kw={'height_ratios':[2,1]})
    handles=[]
    for model,f in frames.items():
        h=draw(axes[0],f[f.phase.eq('development')],model);handles.append(h)
        draw(axes[0],f[f.phase.eq('test')],model,label=False)
        # Do not draw an unmarked bridge across the independent-account boundary.
        for phase in ('development','test'):
            part=f[f.phase.eq(phase)].copy();part['negative_drawdown']=-100*part.linked_drawdown
            draw(axes[1],part,model,y='negative_drawdown',label=False)
    for ax in axes:
        ax.axvspan(left,pd.Timestamp('2020-01-01'),color='.94',zorder=-10)
        ax.axvspan(pd.Timestamp('2026-01-01'),right,color='.94',zorder=-10)
        for d in ('2020-01-01','2026-01-01'):ax.axvline(pd.Timestamp(d),ls=':',color='.4',lw=1)
        ax.grid(axis='y',color='.88',lw=.6);ax.set_xlim(left,right)
    axes[0].set_ylabel('Linked display wealth (initial = 1)');axes[1].set_ylabel('Linked-series drawdown (%)')
    for d,text in [('2019-01-01','Development: 2018-2019'),('2023-01-01','Primary test: 2020-2025'),('2026-06-01','2026 confirmation')]:
        axes[0].text(pd.Timestamp(d),.98,text,transform=axes[0].get_xaxis_transform(),ha='center',va='top',fontsize=11)
    axes[0].legend(handles=handles,ncol=3,loc='upper left',bbox_to_anchor=(0,.91),fontsize=9,framealpha=.95)
    axes[1].set_xticks([left]+[pd.Timestamp(year,1,1) for year in range(2019,2027)])
    axes[1].set_xticklabels([str(year) for year in range(2018,2027)])
    fig.suptitle('Return forecasts and risk allocation: complete displayed history',fontsize=16,y=.98)
    fig.text(.065,.025,'Account reset in 2020: test wealth is scaled by terminal development wealth for display only.\nDevelopment is used for selection; 2026 continues the test account. After costs; data through 6 November 2026.',fontsize=10,va='bottom')
    fig.subplots_adjust(left=.065,right=.98,top=.92,bottom=.12,hspace=.13)
    save_figure(fig,DEST/'全时段净值与回撤');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(16,5.4))
    windows=[(2018,2019,'Development: 2018-2019'),(2020,2025,'Primary test: 2020-2025'),(2026,2026,'2026 confirmation: through 6 November')]
    for ax,(a,b,title) in zip(axes,windows):
        for model,f in frames.items():
            part=f[f.date.dt.year.between(a,b)].copy()
            baseline=float(part.nav.iloc[0]/(1+part.net_return.iloc[0]));part['rebased_nav']=part.nav/baseline
            draw(ax,part,model,y='rebased_nav')
        ax.set_title(title,fontsize=11);ax.axhline(1,color='.7',lw=.7);ax.grid(axis='y',color='.9')
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3,maxticks=6));ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
        ax.set_ylabel('Wealth / value at period opening')
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=6,loc='upper center',bbox_to_anchor=(.5,.93),fontsize=9)
    fig.suptitle('Separately normalized wealth in each evaluation period',fontsize=15,y=.99)
    fig.text(.05,.025,'Independent vertical scales. Development is not OOS. The 2026 opening value is the final 2025 account value.',fontsize=10)
    fig.subplots_adjust(left=.05,right=.985,top=.80,bottom=.17,wspace=.25)
    save_figure(fig,DEST/'分阶段净值');plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(15,10),sharex=True)
    for ax,model in zip(axes.flat,MODELS):
        f=frames[model]
        for phase in ('development','test'):
            draw(ax,f[f.phase.eq(phase)],model,label=False)
            if model!='Equal_weight':
                base=frames['Equal_weight'];ax.plot(base.loc[base.phase.eq(phase),'date'],base.loc[base.phase.eq(phase),'linked_nav'],color='.75',lw=.8,zorder=-1)
        for d in ('2020-01-01','2026-01-01'):ax.axvline(pd.Timestamp(d),color='.5',ls=':',lw=.8)
        ax.set_title(f'{FIG_LABELS[model]}: terminal linked wealth {f.linked_nav.iloc[-1]:.3f}',fontsize=11)
        ax.grid(axis='y',color='.9');ax.xaxis.set_major_locator(mdates.YearLocator(2));ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    fig.suptitle('Individual strategy wealth (gray: equal-weight reference)',fontsize=15)
    fig.text(.07,.025,'Account reset in 2020. Linked display wealth does not represent uninterrupted holdings or an all-period OOS strategy.',fontsize=10)
    fig.subplots_adjust(left=.07,right=.98,top=.93,bottom=.09,hspace=.29,wspace=.18)
    save_figure(fig,DEST/'各模型净值');plt.close(fig)


def main():
    frames,summary,annual=prepare();plots(frames)
    print(summary[['模型','区间','total_return','annualized_return','annualized_volatility','Sharpe','maximum_drawdown']].to_string(index=False))
    log(f'Full history presentation ready: {len(frames[MODELS[0]])} dates, {len(summary)} period records, {len(annual)} year records')


if __name__=='__main__':main()
