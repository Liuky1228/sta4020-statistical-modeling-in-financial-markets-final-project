"""Readable economic case studies and publication figures from frozen trade records."""
import sys,json,html,textwrap
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np
import pandas as pd
from figure_style import apply_style,save_figure,polish
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

OUT=ROOT/'output/return_economic_attribution_20261110';BASE=ROOT/'output/linear_signal_comparison_20261110'
MODELS=['STOCK_JEPA','LinearHistory','LinearHistoryRank'];NAMES=['STOCK-JEPA','History linear (MSE)','History linear (RankIC)'];COLORS=['#6856A0','#16856D','#A07836'];FIGURES=[]
def read(p):return json.loads(Path(p).read_text('utf-8'))
def nav_data(model):
    path=OUT/'plot_data'/('nav_'+model+'.csv')
    if path.exists():return pd.read_csv(path,parse_dates=['date'])
    f=pd.read_parquet(BASE/f'portfolios/{model}/backtests/test/GARCH_X_lambda2/nav.parquet');path.parent.mkdir(exist_ok=True);f.to_csv(path,index=False);return f
def save(fid,title,fig,note):
    fig.suptitle(title,y=.985,fontsize=16);fig.text(.025,.015,note,fontsize=9,va='bottom')
    if fig.get_layout_engine():fig.get_layout_engine().set(rect=(0,.11,1,.78))
    r=save_figure(fig,OUT/'figures'/fid,panel_context=title,panel_directory=OUT/'single_figures'/fid)
    FIGURES.append({'id':fid,'title':title,'caption':note,'png':'figures/'+fid+'.png','svg':'figures/'+fid+'.svg',
        'panels':[{'title':p['panel_title'],'png':str(Path(p['prefix']).with_suffix('.png').relative_to(OUT)),
                   'svg':str(Path(p['prefix']).with_suffix('.svg').relative_to(OUT))} for p in r['panels']]});plt.close(fig)

def plots(q,cases):
    fig,axes=plt.subplots(1,2,figsize=(13,12),layout='constrained')
    for ax,columns,labels,title in zip(axes,[[m+'_return' for m in MODELS],['active_LinearHistory','active_LinearHistoryRank']],
        [NAMES,['Deep minus\nMSE linear','Deep minus\nRankIC linear']],['Net portfolio return (%)','Active net return (percentage points)']):
        values=q[columns].to_numpy()*100;ax.imshow(values,cmap='PiYG',vmin=-35,vmax=35,aspect='auto')
        for i in range(len(q)):
            for j in range(len(columns)):ax.text(j,i,f'{values[i,j]:+.1f}',ha='center',va='center',fontsize=9)
        ax.set(xticks=range(len(columns)),xticklabels=labels,yticks=range(len(q)),yticklabels=[x+('*' if x=='2026Q4' else '') for x in q.quarter],title=title)
        ax.axhline(23.5,color='black',ls='--',lw=1)
    save('01_all_quarters','All calendar-quarter comparisons',fig,'Cases are selected retrospectively by recorded rules, including a counterexample. 2026 is confirmation; 2026Q4* ends on 6 November.')
    fig,ax=plt.subplots(figsize=(12,5.8),layout='constrained');x=np.arange(len(cases));width=.19
    for j,(key,label,color) in enumerate([('market_return','CSI 800 total-return proxy','#888888'),('size_return_gap','Small minus large','#6856A0'),
            ('momentum_return_gap','63-day winners minus losers','#16856D'),('volatility_return_gap','Low minus high volatility','#A07836')]):
        ax.bar(x+(j-1.5)*width,[100*c[key] for c in cases],width,label=label,color=color)
    ax.axhline(0,color='.3',lw=.8);ax.set(xticks=x,xticklabels=[c['quarter'] for c in cases],ylabel='Return / leg-return difference (percentage points)');ax.legend(ncol=2,fontsize=9);polish(ax)
    save('02_case_market_styles','Observed market and style conditions',fig,'Style groups use lagged known characteristics of historical constituents. Gross observed-endpoint diagnostics; not published factors or tradable NAV.')
    for number,c in enumerate(cases,3):
        quarter=c['quarter'];fig,axes=plt.subplots(2,2,figsize=(15,10.5),layout='constrained');ax=axes[0,0]
        for model,name,color in zip(MODELS,NAMES,COLORS):
            f=nav_data(model);f=f[f.date.between(c['start'],c['end'])]
            opening=float(f.nav.iloc[0]/(1+f.net_return.iloc[0]));ax.plot(f.date,f.nav/opening,label=name,color=color,lw=1.5)
        ax.set(title='Actual net wealth within the quarter',ylabel='Wealth / opening NAV',xlabel='Date');ax.legend(fontsize=8);ax.xaxis.set_major_locator(mdates.MonthLocator());ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'));polish(ax)
        ax=axes[0,1];x=np.arange(4);labels=['Larger\nsize','Stronger\nmomentum','Higher\nvolatility','Higher\nAmihud'];fields=['size','momentum','volatility','liquidity_cost']
        for j,(model,name,color) in enumerate(zip(MODELS,NAMES,COLORS)):ax.bar(x+(j-1)*.24,[100*c[model+'_'+f+'_percentile'] for f in fields],.24,label=name,color=color)
        ax.set(xticks=x,xticklabels=labels,title='Mean lagged holdings characteristics',ylabel='Cross-sectional percentile (0-100)',ylim=(0,100));ax.legend(fontsize=8,ncol=1);polish(ax)
        sectors=pd.read_csv(OUT/f'cases/{quarter}/industry_attribution.csv')
        for ax,control,title in zip(axes[1],MODELS[1:],['Industry contributions: deep minus MSE linear','Industry contributions: deep minus RankIC linear']):
            s=sectors[sectors.control.eq(control)].copy();industry=s[~s.industry.isin(['Cash interest','Fees','Unreported tiny positions'])]
            top=industry.loc[industry.active_return_contribution.abs().nlargest(6).index];other=float(industry.active_return_contribution.sum()-top.active_return_contribution.sum())
            extra=float(s[s.industry.isin(['Cash interest','Fees','Unreported tiny positions'])].active_return_contribution.sum())
            top=pd.concat([top[['industry','active_return_contribution']],pd.DataFrame([{'industry':'Other industries','active_return_contribution':other},{'industry':'Fees, cash and tiny positions','active_return_contribution':extra}])],ignore_index=True).sort_values('active_return_contribution')
            values=100*top.active_return_contribution;ax.barh(range(len(top)),values,color=['#16856D' if v>=0 else '#B65A59' for v in values]);ax.axvline(0,color='.3',lw=.7)
            ax.set(yticks=range(len(top)),yticklabels=[textwrap.fill(x,28) for x in top.industry],title=title,xlabel='Quarterly return contribution (percentage points)');ax.grid(axis='x',color='.9')
        save(f'{number:02d}_case_{quarter}',quarter+': recorded performance, exposures and contributions',fig,'Accounting attribution reconciles to the return difference. Holdings percentiles use prior-close information. Economic mechanisms remain reasonable guesses.')
    timing_plot()

def timing_plot():
    fig,axes=plt.subplots(2,1,figsize=(12,8),layout='constrained');stocks=['002821.XSHE','300759.XSHE','688385.XSHG'];colors=['#6856A0','#16856D','#A07836']
    path=OUT/'plot_data/legacy_closing_weights.csv'
    if path.exists():weights=pd.read_csv(path,parse_dates=['date']).set_index('date')
    else:
        f=pd.read_parquet(BASE/'portfolios/STOCK_JEPA/backtests/test/GARCH_X_lambda2/holdings.parquet');f=f[f.date.between('2023-12-01','2024-02-02')]
        nav=nav_data('STOCK_JEPA');dates=pd.DatetimeIndex(nav.loc[nav.date.between('2023-12-01','2024-02-02'),'date'])
        weights=pd.DataFrame(index=dates)
        for symbol in stocks:weights[symbol]=f[f.symbol.eq(symbol)].set_index('date').weight.reindex(dates,fill_value=0)
        weights.index.name='date';path.parent.mkdir(exist_ok=True);weights.to_csv(path)
    for symbol,color in zip(stocks,colors):
        # A missing sparse-holdings row means no reported position, not a price
        # gap to forward-fill. Use actual exchange sessions and zero after sale.
        q=weights[symbol]
        axes[0].plot(q.index,100*q,label=symbol,color=color)
    axes[0].axvline(pd.Timestamp('2024-01-02'),color='.4',ls=':',label='New annual model available');axes[0].axvline(pd.Timestamp('2024-01-26'),color='.4',ls='--',label='Scheduled sale executed')
    axes[0].set(title='Legacy positions remained until scheduled execution',ylabel='Actual closing weight (%)',xlabel='Date');axes[0].legend(ncol=2,fontsize=9);polish(axes[0])
    timeline=pd.read_csv(OUT/'cases/2024Q1/signal_and_holding_timeline.csv');q=timeline[timeline.signal_date.eq('2024-01-02')&timeline.symbol.isin(stocks)].drop_duplicates('symbol').set_index('symbol').loc[stocks]
    axes[1].bar(range(3),100*q.STOCK_JEPA_forecast_percentile,color=colors);axes[1].set(xticks=range(3),xticklabels=stocks,ylim=(0,100),ylabel='Forecast percentile (0-100)',title='New-model forecast ranks on 2 January 2024');polish(axes[1])
    save('06_signal_execution_timing','Forecast revision and portfolio implementation timing',fig,'Low forecast ranks did not trigger an allocation call on 2 January. These are recorded facts; no counterfactual earlier-sale return is claimed.')

def narrative(q,cases):
    lines=['增量收益的记录归因与经济解释（2026-11-10）','',
        '范围：固定GARCH-X风控下，深度收益信号与两类历史线性收益信号形成的实际组合。未重训模型、修改信号或改动原有成交。',
        '下面的会计归因解释整个策略的主动收益差，不等同于精确分离神经网络非线性模块或正交化增量信号u单独创造的收益。',
        '区分三层：事实（市场代理、持仓、信号和成交）；记账归因（个股、行业、现金、费用）；Reasonable guess（与这些记录一致的经济机制假设）。',
        '案例选取是事后描述：全部季度均列示；从2020-2025选最大共同优势、同时胜出时最高深度收益，以及共同劣势反例。未据此改造交易规则。',
        '市场风格代理使用上一收盘日的历史股池与特征分组，随后在各组的可观察收益端点评价；不是标准SMB/MOM因子，也不是含成本可交易组合。',
        '每期资产损益=期末持仓价值-期初持仓价值-买入现金流+卖出现金流-内部换股转移；现金利息、费用和极小持仓记录阈值余项单列。',
        '各季度损益按各自期初NAV缩放，逐项相加可精确对上两策略季度收益之差。行业项是持仓路径的会计贡献，不是纯Brinson行业配置效应或风险调整alpha。','']
    stories={
      '2022Q3':('下跌环境中的选择性量价判断',
        '市场代理季度下跌13.51%；63日赢家相对输家分组落后4.44个百分点，低波动组相对高波动组领先7.66个百分点。深度策略亏损较少，并非获得正的绝对收益。',
        '通讯行业持仓差异分别贡献约1.55/1.59个百分点（相对MSE/RankIC线性）。长飞光纤季度主动贡献约1.32个百分点，三美股份约0.91个百分点，均是对应持仓路径产生的记账损益。',
        '7月11日，三美股份过去63日收益约13.19%、相对成交额高于21日均值28.91%；深度预测排序约99.37百分位，两线性约30.71/64.34百分位。7月12日深度策略新建约3%仓位，两线性未持有；该次实质持仓至8月10日退出。',
        'Reasonable guess：深度模型可能较有选择地识别了下跌市场中少数个股的相对强势与量价持续性，而排序线性模型在一些股票上更偏向弱势反转。例如7月11日新城控股的深度排序约11.48百分位，排序线性约99.37百分位，随后持仓路径形成差异。',
        '边界：当季通用动量分组并不占优，不能把案例概括为简单追逐动量或已证明学会避险。长飞光纤仓位始于6月20日，不可误写成7月新买入。'),
      '2025Q3':('上涨与高波动风格中的参与度及个股差异',
        '市场代理上涨20.85%；63日赢家分组相对输家领先27.44个百分点，低波动组相对高波动组落后28.51个百分点。深度策略上涨16.34%，仍未跑赢市场代理。',
        '深度持仓平均动量百分位约52.0，MSE线性约30.8、排序线性约41.9；波动率百分位约45.4、19.8、44.3。相对MSE线性的优势部分伴随更强的进攻性暴露；相对排序线性不能仅由波动暴露解释。',
        '化工相关持仓会计贡献约5.14/4.39个百分点（相对MSE/RankIC线性）。中复神鹰7月22日深度排序约97.82百分位，两线性约30.94/56.10百分位；7月23日深度新建约3%仓位，两线性未持有，9月19日退出；季度主动贡献约0.89个百分点。',
        'Reasonable guess：深度预测可能更积极地识别了部分价量配合和趋势延续路径，因而比极度收缩的MSE线性策略更好参与上涨；与排序线性的差异则更多体现为具体标的和持有路径的取舍。',
        '边界：不能声称神经网络理解了化工基本面或某个产业叙事；收益输入没有这些直接信息。也有明显错失，例如未持有英维克，相对排序线性带来约-2.27个百分点贡献。'),
      '2024Q1':('反例：风格暴露与信号进入组合的时间差',
        '市场代理上涨1.56%，但小市值分组相对大市值落后10.40个百分点、低波动组相对高波动组领先14.23个百分点，显示内部风格分化。深度策略落后两类线性。',
        '深度持仓平均市值百分位38.9，对照68.8/54.6；波动率百分位51.2，对照21.8/45.1；Amihud百分位66.9，对照43.0/50.7。其持仓更偏小市值、相对高波动及较高流动性成本代理。',
        '但新模型在1月2日已经把凯莱英、康龙化成、复旦微电降至约20.82/17.30/13.58百分位，21日预测分别为-3.33%/-3.57%/-3.88%。它们从1月3日收盘到2月1日的实际标签为-18.48%/-23.98%/-28.28%。',
        '三只旧仓分别始于2023年11月28日、12月27日、12月13日；1月2日不是调仓决策日，1月25日才形成计划、1月26日卖出。季度个股损益贡献约-0.64/-0.74/-0.66个百分点（这些股票在对应线性组合中无同等持仓）。',
        'Reasonable guess：除了不利的风格暴露，新年度收益判断与既定21日调仓规则之间的更新间隔，也可能限制预测增量兑现。记录支持“模型已降低评价、组合仍承接旧仓”，不支持笼统断言“新模型完全没看出这些股票的风险”。',
        '边界：低排序不等于当天重新优化一定清仓；提前调仓还会改变后续持仓、费用和风险约束。本轮没有计算更早卖出能赚多少，也没有据此修改调仓规则。')}
    narratives=[]
    for c in cases:
        key=c['quarter'];title,*paragraphs=stories[key];lines += [key+'：'+title,
            f'实际季度净收益：深度 {c["STOCK_JEPA_return"]:.2%}；MSE线性 {c["LinearHistory_return"]:.2%}；RankIC线性 {c["LinearHistoryRank_return"]:.2%}。',
            f'深度相对收益差：{100*c["active_LinearHistory"]:+.2f}/{100*c["active_LinearHistoryRank"]:+.2f}个百分点。']+paragraphs
        reconc=read(OUT/f'cases/{key}/reconciliation.json')
        for r in reconc:lines.append(f'{r["control"]}：个股损益 {100*r["stock_PnL_contribution"]:+.4f}pp，费用 {100*r["fee_contribution"]:+.4f}pp，现金 {100*r["cash_contribution"]:+.6f}pp；总归因核对误差 {r["reconciliation_error"]:.2e}。')
        lines+=['证据：cases/'+key+'/ 内的个股和行业归因、持仓区间、信号时间线、成交、调仓记录。','']
        narratives.append({'quarter':key,'title':title,'paragraphs':paragraphs})
    lines+=['解释时可用的表述：本案例与深度模型更善于识别特定环境下的量价关系这一合理猜测一致；它没有单独识别神经网络内部机制，也不排除风险暴露、正则化、信号尺度、优化约束和实施时点等解释。',
        '外部市场事件、资金身份、订单流、产业基本面等没有由这些记录直接证实，不作为既定事实写入。证券简称仅作展示，不作为历史预测输入。',
        '2026仅在全季度表中作为确认期资料列示，2026Q4截至11月6日；三个主案例全部来自2020-2025。']
    (OUT/'经济归因与案例说明.txt').write_text('\n'.join(lines)+'\n','utf-8');(OUT/'economic_interpretations.json').write_text(json.dumps(narratives,ensure_ascii=False,indent=2),'utf-8')

def main():
    apply_style();(OUT/'figures').mkdir(exist_ok=True);q=pd.read_csv(OUT/'all_calendar_quarters.csv');cases=read(OUT/'selected_cases.json');plots(q,cases);narrative(q,cases)
    (OUT/'figure_catalog.json').write_text(json.dumps(FIGURES,indent=2),'utf-8')
    body='<!doctype html><html lang="en"><meta charset="utf-8"><title>Economic attribution cases</title><style>body{font-family:"Times New Roman",serif;max-width:1200px;margin:35px auto;color:#171717}img{width:100%}article{margin:40px 0}p{font-size:17px;line-height:1.5}</style><h1>Economic attribution of recorded active performance</h1><p>Frozen portfolios; no retraining or trade changes. Accounting attribution and explicitly tentative economic interpretations.</p><p><a href="经济归因与案例说明.txt">Chinese case interpretations</a> | <a href="all_calendar_quarters.csv">All calendar quarters</a> | <a href="ledger_reconciliation.json">Ledger reconciliation</a></p>'
    for c in cases:body+=f'<p>{c["quarter"]}: <a href="cases/{c["quarter"]}/stock_attribution.csv">Stock contributions</a> | <a href="cases/{c["quarter"]}/industry_attribution.csv">Industry contributions</a> | <a href="cases/{c["quarter"]}/signal_and_holding_timeline.csv">Signal and holdings timeline</a> | <a href="cases/{c["quarter"]}/material_holding_episodes.csv">Entry and exit episodes</a></p>'
    for r in FIGURES:
        body+=f'<article><h2>{html.escape(r["title"])}</h2><img src="{r["png"]}"><p>{html.escape(r["caption"])}</p><p><a href="{r["png"]}">Combined PNG</a> | <a href="{r["svg"]}">Combined SVG</a></p><details><summary>Individual panels</summary><ul>'+''.join(f'<li>{html.escape(p["title"])}: <a href="{p["png"]}">PNG</a> | <a href="{p["svg"]}">SVG</a></li>' for p in r['panels'])+'</ul></details></article>'
    (OUT/'index.html').write_text(body+'</html>','utf-8');print('Figures',len(FIGURES),'standalone panels',sum(len(f['panels']) for f in FIGURES),flush=True)

if __name__=='__main__':main()
