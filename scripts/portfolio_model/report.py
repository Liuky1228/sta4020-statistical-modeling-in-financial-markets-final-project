"""Readable results and scientific charts for the complete portfolio workflow."""
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[2]/'output/portfolio_v1/.matplotlib'))
import numpy as np
import pandas as pd
from .core import *

def plots():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    lock=read(OUT/'locked_selection.json');aversion=lock['common_risk_aversion'];selected=lock['selected_risk_model']
    variants=['Equal_weight','Alpha_only']+cfg()['risk_models'];frames={}
    for variant in variants:frames[variant]=pd.read_parquet(OUT/f'backtests/test/{variant}_lambda{aversion:g}/nav.parquet')
    colors={'Equal_weight':'.55','Alpha_only':'#8c6d31','GARCH':'black','GARCH_X':'#7570b3','GJR':'#1b9e77','GJR_X':'#d95f02'}
    from figure_style import apply_style,save_figure,LABELS
    apply_style()
    fig,axes=plt.subplots(3,1,figsize=(12,11),layout='constrained')
    for variant,f in frames.items():
        lw=2.2 if variant==selected else 1.2;label=LABELS[variant]+(' (development selected)' if variant==selected else '')
        axes[0].plot(f.date,f.nav,label=label,color=colors[variant],lw=lw)
        dd=1-f.nav/np.maximum.accumulate(f.nav);axes[1].plot(f.date,-100*dd,color=colors[variant],lw=lw)
    axes[0].set(ylabel='Net wealth',title='Return forecasts + risk allocation + lagged constrained execution; after costs');axes[0].legend(ncol=3,fontsize=8)
    axes[1].set(ylabel='Drawdown (%)',title='Drawdown of each strategy own simulated holdings')
    for a in axes[:2]:a.axvline(pd.Timestamp('2026-01-01'),color='.5',ls='--',lw=.8);a.grid(axis='y',color='.9')
    metrics=pd.read_parquet(OUT/'evaluation/performance.parquet');p=metrics[metrics.period.eq('primary_OOS')].set_index('model').reindex(variants)
    x=np.arange(len(variants));axes[2].bar(x,p.Sharpe,color=[colors[v] for v in variants]);axes[2].set(xticks=x,xticklabels=[LABELS[v] for v in variants],ylabel='Sharpe ratio',title='2020-2025 primary test, same allocation rules across risk models')
    axes[2].axhline(0,color='.3',lw=.7);save_figure(fig,OUT/'evaluation/portfolio_results');plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,4.5),layout='constrained');base=frames['GARCH'].set_index('date').nav
    for variant in ('GARCH_X','GJR','GJR_X'):
        f=frames[variant];relative=f.nav.to_numpy()/base.reindex(f.date).to_numpy()-1
        ax.plot(f.date,100*relative,color=colors[variant],label=LABELS[variant],lw=1.4)
    ax.axhline(0,color='black',lw=.8);ax.axvline(pd.Timestamp('2026-01-01'),color='.5',ls='--',lw=.8)
    ax.set(ylabel='Relative wealth vs GARCH (%)',title='Risk-model differences under identical return forecasts and allocation rules')
    ax.legend(ncol=3);ax.grid(axis='y',color='.9');save_figure(fig,OUT/'evaluation/risk_model_differences');plt.close(fig)

def build_report():
    lock=read(OUT/'locked_selection.json');metrics=pd.read_parquet(OUT/'evaluation/performance.parquet');audit=read(OUT/'audit.json')
    risk=read(OUT/'evaluation/actual_holdings_VaR_ES.json');tests=read(OUT/'evaluation/paired_return_tests.json');ci=read(OUT/'evaluation/paired_Sharpe_bootstrap.json')
    qlike=read(OUT/'evaluation/individual_variance_QLIKE.json');cal,_=metadata();aversion=lock['common_risk_aversion'];selected=lock['selected_risk_model']
    diagnostics=read(OUT/'evaluation/allocation_diagnostics.json');future=read(OUT/'future_information_audit.json')
    def pct(x):return f'{100*x:.2f}%'
    primary=metrics[metrics.period.eq('primary_OOS')].set_index('model');main=primary.loc[selected];base=primary.loc['GARCH'];gjr=primary.loc['GJR']
    lines=['STA4020 收益预测与风控组合回测报告',f'数据截至 {cal[-1].date()}。',
      '完成范围：沿用已经训练的收益预测，构造投资组合，模拟动态调仓、成交限制、成本和公司换股，评价每条策略自己的净值及持仓风险。',
      f'主要结论：开发期选择的{selected}在2020—2025年年化收益{pct(main.annualized_return)}、波动{pct(main.annualized_volatility)}、Sharpe {main.Sharpe:.4f}、最大回撤{pct(main.maximum_drawdown)}。',
      f'相对普通GARCH，该主版本年化收益差{100*(main.annualized_return-base.annualized_return):+.4f}个百分点，Sharpe差{main.Sharpe-base.Sharpe:+.5f}，最大回撤差{100*(main.maximum_drawdown-base.maximum_drawdown):+.4f}个百分点。',
      f'GJR的测试点估计略好：年化收益差{100*(gjr.annualized_return-base.annualized_return):+.4f}个百分点、Sharpe差{gjr.Sharpe-base.Sharpe:+.5f}，但配对置信区间仍含零，未证明稳健击败普通GARCH。',
      '不同GARCH的组合差异较小；四种风险策略的有效持股约36只，接近3%单股上限下的最低分散程度，强收益排序及仓位上限限制了风险估计变化对权重的影响。',
      '仅收益信号对照取得更高收益和Sharpe，但波动及回撤也更高；本轮风控以部分收益为代价降低了风险，不能将其描述为所有指标同时占优。',
      '',
      '一、训练与测试切分',
      '2018—2019年为开发期。收益模型既有年度训练保持不变；风险模型季度滚动估计，仅使用拟合截止时已知收益与公司特征。',
      '组合参数与风险模型选择均只使用截至2019-12-31的开发期净值，2020—2025为主要测试，2026为确认段。',
      '模型设计曾受到此前样本外风险诊断启发，因此这里是按时间推进的样本外预测和策略评估，不是整个研发过程完全未触碰的最终留出实验。',
      f'共用风险厌恶参数候选2、10、50，以四种风控模型开发期平均Sharpe选定 {aversion:g}。',
      f'在这一共用参数下，开发期选择的风险模型是 {selected}；测试期表现不会反过来改变该选择。',
      f'收益预测统一截面校准斜率 {read(OUT/"alpha_calibration.json")["slope"]:.6f}，只使用开发期完整21日标签，校准保持排名。',
      '',
      '二、组合数学模型与共用规则',
      '目标：最大化 mu_calibrated^T w - lambda/2 * w^T Sigma21 w - 0.001*sum(abs(w-w_current))。',
      '约束：股票目标权重之和为1、不做空、单股通常不超过3%、行业权重不超过同一合格股票池等权权重+10个百分点。',
      '对中心化21日损失施加95% ES预算，预算统一为普通GARCH等权参考ES的1.25倍。它是四个模型完全相同的绝对预算。',
      '使用实际情景尾部的切平面，求解后核对完整情景ES。如果满仓、冻结持仓和预算共同导致全候选池不可行，采用高惩罚显式松弛并记录金额，不宣称严格满足。',
      '候选从最高预测收益的150只开始，加入现有持仓及行业代表；需要时扩大候选池，不根据未来收益或未来可成交情况筛选。',
      '普通GARCH、GARCH-X、GJR、GJR-X只改变波动递推；收益预测、股票资格、情景构造、收缩、成本和调仓规则共用。',
      'GJR增加负向冲击项，以历史行业负向二阶矩归一化；参数正性和总持续性受限，公司版保留六个公司变量、缺失指示及金融杠杆交互。',
      'GJR采用固定的行业动态logit收缩，原GARCH采用既有动态系数收缩；比较的是完整风险模块，不是只改一个系数的严格消融。组合层规则全部相同。',
      '',
      '三、风险情景与调仓',
      '风险情景采用截至决策日已知的756个交易日标准化创新，枚举736个连续21日历史块，保留同一历史日的共同市场冲击。',
      '各模型使用自己的条件期望方差路径缩放同一套创新。先更新入场前一天的期望状态，再计算21个持有区间。',
      '该方法以条件期望路径近似未来方差，未完整积分未来波动不确定性，不等于完整随机GARCH路径模拟；它避免此前极少数反复大冲击路径主导算术协方差。历史块重叠，不能当736个独立统计样本。',
      '期望方差递推来自各GARCH模型的创新矩假设，历史块则近似保留残余序列依赖；两者结合是半参数风险预测方法，不宣称是严格某个Lévy-GARCH过程的精确分布。',
      '协方差以15%权重向保留共同风险的常数相关目标收缩；不足历史的创新采用当时历史行业每日中位数代理，代理创新不写回原始收益。',
      '固定每21个交易日形成调仓决策；另在持仓预测日波动超过等权参考1.35倍、现金超过3%或单股实际权重超过4.5%时触发重算，触发冷却5日。',
      '风险触发时风险厌恶乘2。所有GARCH版本使用同一触发函数；具体触发日期可能因为持仓与风险预测不同而不同。',
      '21日是收益预测和配置风险的展望期限，风险触发可以提前改变实际持有期；净值按实际成交路径计算。',
      '1/N基准按固定21日调仓，不使用风险择时；Alpha_only对照使用同一收益信号、单股/行业/成本约束，但不使用方差惩罚及ES预算。',
      '',
      '四、交易账本',
      '决策在t收盘后，最早t+1收盘执行；下一日涨跌停、停牌等只作为成交约束，不用于提前更换股票。',
      '模拟买卖都按实际可交易标记执行，每笔成交金额双边各收单边10bp研究成本；未成交订单当日取消。',
      '已知ST或移出股票池的退出单在后续交易日持续尝试，不能卖出则保留原持仓。卖出受阻时不会假设现金已经到账。',
      '目标满仓，实际短暂现金来自成交受限、成本或退出后等待重新投资；未借款补足仓位。现金按滞后一日收益率的已有无风险代理计息。',
      '价格使用复权总收益研究单位，普通分红和拆股不重复入账；允许碎股，不声称符合真实最小手数或具体资金规模容量。',
      '换股按公告比例承接为股份权利，先用当时可见的存续公司市场价格估值，无法报价时明确延用最后可见价值；交付上市前不可卖出。',
      '新增核对了中国重工、东兴证券、信达证券换股，海通承接股份的可交易日也已补充。比例和来源见inputs/conversion_instructions.json，仅用于事件账本。',
      '000540退市后承接为400174。本地缺少可靠退市板块成交数据，保留不可交易权利并按最后可见价值列账；这项估值不是实际可变现价格。',
      'evaluation/unquoted_rights_zero_valuation_sensitivity.json另给出同一成交路径下把该未报价权利重估为零的结果；没有假设收到清算现金。',
      '缺少无法解决的终止上市结算时程序会停止该回测，不会按零清算或删除亏损持仓。',
      '',
      '五、主要测试结果 2020—2025',
      '所有以下收益、波动率和最大回撤均来自各条策略自己的模拟成交后、扣除成本的净值；不再是独立等权风险探针。',
      '年化统一采用252交易日。Sharpe使用日度净收益减无风险代理。换手是买入加卖出成交额除净值的双边口径。',
      '模型 | 年化收益 | 年化波动 | Sharpe | 最大回撤 | 年化双边换手',
    ]
    order=['Equal_weight','Alpha_only']+cfg()['risk_models']
    for period,title in [('primary_OOS',None),('confirmation','六、2026确认段'),('full_OOS','七、2020至2026完整测试')]:
        if title:lines+=['',title,'2026不足完整一年，年化值应谨慎解释。' if period=='confirmation' else '2026从2025年末持仓连续承接，没有为确认段重置或重选参数。']
        for model in order:
            r=metrics[metrics.model.eq(model)&metrics.period.eq(period)].iloc[0]
            lines.append(f'{model} | {pct(r.annualized_return)} | {pct(r.annualized_volatility)} | {r.Sharpe:.4f} | {pct(r.maximum_drawdown)} | {r.annualized_gross_turnover:.2f}')
    lines+=['','八、相对于普通GARCH的证据',
      '以下统计量以共同测试日期的净收益比较；Sharpe区间采用配对63交易日循环块bootstrap，2000次。区间未校正多模型研发搜索，属于描述性证据。']
    for model in ('GARCH_X','GJR','GJR_X'):
        row=next(a for a in tests if a['period']=='primary_OOS' and a['model']==model)
        b=next(a for a in ci if a['period']=='primary_OOS' and a['model']==model)
        lines.append(f'{model}：平均日净收益差{row["mean_daily_return_difference"]:.8f}，HAC p={row["HAC_pvalue"]:.4f}；Sharpe差95%区间[{b["Sharpe_difference_CI_low"]:.4f}, {b["Sharpe_difference_CI_high"]:.4f}]。')
    lines+=['同一收益信号下，差异来自风险输入导致的权重变化、风险触发时点及相应换手成本。以下暴露差异是描述性证据，不作为公司特征的因果效应。']
    for row in diagnostics:
        if row['model'] not in cfg()['risk_models']:continue
        lines.append(f'{row["model"]}：对普通GARCH平均主动权重差{pct(row["mean_active_share_vs_GARCH"])}，有效持股数{row["mean_effective_holdings"]:.1f}，全年算术成本拖累{pct(row["arithmetic_annual_cost_drag"])}，完整期间额外触发{row["dynamic_decisions"]}次，显式ES预算松弛{row["dates_with_target_ES_budget_slack"]}次。')
    lines+=['','九、策略实际持仓的风险检验',
      '日度VaR/ES预测的对象是当天模拟成交后实际持仓，持仓权重来自账本；检验的损失是下一收盘、下一次调仓成本扣除前的市场估值损失。',
      '策略绩效则使用扣除费用后的净值。目标组合风险在decisions.parquet另存，不能将目标权重风险与实际持仓风险混用。']
    for model in order:
        row=next(a for a in risk if a['model']==model and a['period']=='primary_OOS' and a['marks']=='all_marks' and a['VaR_level']==.95)
        lines.append(f'{model}：95%VaR超越{row["exceedances"]}/{row["observations"]}={pct(row["exceedance_rate"])}，Kupiec p={row["Kupiec_pvalue"]:.4f}，独立性p={row["Christoffersen_ind_pvalue"]:.4f}，条件覆盖p={row["Christoffersen_CC_pvalue"]:.4f}，FZ0={row["FZ0_mean"]:.6f}。')
    lines+=['四个GARCH版本的95%VaR超越率约3.85%—4.06%，低于名义5%，但独立性与条件覆盖检验仍拒绝。尾部预测偏保守且超越有聚集，不能因为组合波动下降就认定风险校准已经合格。']
    lines+=['','十、限制与核验',
      '回测假设可按下一日收盘价完成允许成交的碎股委托；未建立盘口冲击、实际佣金税率变迁、投资规模和逐笔排队模型。',
      '股份权利估值及停牌延用价格会平滑部分日度收益，相关暴露在净值文件中逐日列示；不把这些日期当有新鲜成交价。',
      '收益模型只在标签路径已完全落在拟合截止日前时使用路径完整性筛选；推断资格和配置不依据未来标签是否完整。这不构成把预测日之后的信息输入策略，但历史训练标签可观测性的样本选择偏差仍需保留。数据供应商历史版本问题也不能由组合成交账本消除。',
      f'新增GJR梯度/因果/非对称3项测试与账本/ES梯度7项测试通过；完整组合结构核验{audit["passed"]}/{audit["checks"]}通过。',
      f'未来信息扰动检查{future["passed"]}/{future["checks"]}通过：改变后续收益预测、未来创新和波动状态，早期情景及配置不变。',
      '主要股票预测和原风险报告保持不变；本次新增代码、数据缓存和结果均在portfolio_model及output/portfolio_v1。',
      '',
      '文件入口',
      'locked_selection.json：开发期确定的共用参数和风险模型。',
      'evaluation/performance.json：全部样本段及年度净绩效。',
      'evaluation/portfolio_results.png：净值、回撤与Sharpe图。',
      'evaluation/risk_model_differences.png：不同风控模型相对普通GARCH的累计净值差异。',
      'evaluation/actual_holdings_VaR_ES.json：每条策略实际持仓的日度风险检验。',
      'evaluation/actual_holdings_stress.parquet：共用压力情景下实际持仓的损失。',
      'evaluation/individual_variance_QLIKE.json：个股方差预测的独立比较，不能与组合净绩效混用。',
      'backtests/test/：各策略逐日净值、持仓、成交、决策、持仓风险预测和换股日志。',
      '复现：PYTHONPATH=scripts；python -X utf8 -m portfolio_model.gjr；python -X utf8 -m portfolio_model.run --stage all；python -X utf8 -m portfolio_model.evaluate；python -X utf8 -m portfolio_model.report。'
    ]
    (OUT/'投资组合回测报告.txt').write_text('\n'.join(lines)+'\n','utf-8')
    artifacts=[]
    for parent in (ROOT/'scripts/portfolio_model',OUT/'evaluation',OUT/'backtests/test'):
        for p in parent.rglob('*'):
            if p.is_file() and '__pycache__' not in str(p):artifacts.append({'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':sha256(p)})
    provenance_paths=[ROOT/'config/portfolio_v1.json',ROOT/'config/portfolio_gjr_v1.json',OUT/'locked_selection.json',OUT/'alpha_calibration.json',OUT/'投资组合回测报告.txt',OUT/'audit.json',OUT/'future_information_audit.json']
    provenance_paths+=sorted((OUT/'inputs').glob('*.json'))
    for p in provenance_paths:
        artifacts.append({'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':sha256(p)})
    write_json(OUT/'completion_manifest.json',{'complete':True,'selected_risk_model':selected,'common_risk_aversion':aversion,
      'audit_checks':audit['checks'],'audit_failed':audit['failed'],'artifacts':artifacts,
      'models_selected_on_test_results':False,'research_process_untouched_holdout':False,
      'performance_object':'own simulated executed portfolios after costs','return_model_retrained':False})
    write_json(OUT/'workflow_status.json',{'phase':'complete','selected_risk_model':selected,'audit_checks_passed':audit['passed']})
    log('Portfolio report complete')

if __name__=='__main__':plots();build_report()
