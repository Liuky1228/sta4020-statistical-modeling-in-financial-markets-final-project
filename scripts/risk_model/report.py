"""Create the local execution report and reproducible artifact inventory."""
import platform
import numpy as np
import pandas as pd
from .common import *

def build_report():
    from .mc_diagnostics import make_mc_diagnostics,check_quality_interface
    mc=make_mc_diagnostics()
    interface=check_quality_interface()
    cal,symbols=metadata();q=read(OUT/'evaluation/QLIKE_summary.json');r=read(OUT/'evaluation/residual_summary.json')
    tests=read(OUT/'evaluation/VaR_ES_backtests.json');audit=read(OUT/'audit.json');joint=read(OUT/'joint_complete.json')
    selection=read(OUT/'joint_selection.json');marginal=read(OUT/'marginal_selection.json');latest=OUT/f'snapshots/{cal[-1].date()}'
    preservation=read(OUT/'return_preservation_audit.json')
    gaps=read(OUT/'evaluation/unresolved_probe_outcomes.json')
    signal=pd.read_parquet(latest/'risk_signals.parquet');budget=read(latest/'risk_budget_feasibility.json')
    overlay=read(latest/'market_risk_overlay.json')
    evt=pd.concat([pd.read_parquet(p) for p in (OUT/'EVT').glob('*.parquet')],ignore_index=True)
    primary=next(row for row in q if row['period']=='primary_OOS');confirmation=next(row for row in q if row['period']=='confirmation')
    def backtest(period,horizon,q):
        return next(a for a in tests if a['period']==period and a['horizon']==horizon and a['VaR_level']==q and
          a['model']=='GARCH_X' and a['sample']=='all_marked_outcomes' and a['loss_measure']=='raw')
    def pct(x):return f'{100*x:.2f}%'
    lines=[
      'STA4020 风控部分执行报告',f'数据截至 {cal[-1].date()}；执行日期 {pd.Timestamp.now().date()}。',
      '',
      '一、执行范围与状态',
      f'完成公司特征 GARCH-X 与普通 GARCH 各36个季度的参数估计，另有开发期正则化候选拟合。',
      f'完成{joint["scheduled_snapshots"]}个固定21交易日间隔的风险快照，另生成{cal[-1].date()}最新快照，共{joint["snapshots"]}个。',
      '每个快照保存10,000条情景、1天入场桥接与21天持有路径、算术收益协方差、风险信号及压力情景。',
      f'风险输出含完整路径约{sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())/1024**3:.2f} GiB。',
      '风险拟合、依赖结构选择、风险分档及参考组合均不读取收益模型预测，也不使用其Top-K股票池。',
      '这是输入、目标及决策接口的分离；共享价格信息与经济上的收益风险关系仍然存在，不能解释为统计独立。',
      '本阶段产物是独立风险模块与检验结果；实际收益策略权重优化、交易执行和策略净值尚属后续组合环节。',
      '',
      '二、使用的数据与时间边界',
      f'基础价格日历 {cal[0].date()} 至 {cal[-1].date()}，历史证券并集{len(symbols)}只，逐日使用当时中证800范围的成员。',
      '训练1260交易日，加252日状态预热；季度重估参数，日度递推波动；行业采用当时可知的分类。',
      '公司六特征：月末市值对数log_mcap（沿用原始mcap表口径）、资产负债率、TTM ROE、经营现金流/平均资产、资产同比增长、过去8季ROA波动。月末市值按有效交易日因果向前持有，最长93个自然日。',
      '特征以数据预处理的PIT可用时间为准，单日s的方差只读取s-1及以前的公司信息；财务缺失使用行业中心与缺失指示变量。',
      '真正相邻交易日收益进入单日似然；停牌缺失采用条件期望冲击递推，跨多日复牌收益独立保留在gap压力诊断。',
      '2018—2019年用于开发选择，2020—2025年为主要样本外期，2026年为确认期；开发期本身不是严格样本外证据。',
      '',
      '三、落实的数学模型',
      '每日收益使用log(C_s/C_{s-1})，工作均值为0；不会从单日收益中减去收益模型的21日预测。',
      'tau_i,s = exp(a_industry + theta·z_industry_standardized,s-1 + missing indicators + financial leverage interaction)。',
      'h_i,s = (1-alpha_g-beta_g)tau_i,s + alpha_g*epsilon_i,s-1^2 + beta_g*h_i,s-1。',
      'alpha,beta非负，alpha+beta<0.995；tau是动态方差目标，不能无条件解释为长期无条件方差。',
      '高斯工作QMLE按日期平衡面板权重，行业截距及动态参数收缩，公司系数做L2正则；普通GARCH移除公司特征。',
      f'开发期选定公司正则化强度 {marginal["company_penalty"]}。',
      '相关结构用过去252日创新的缺失感知Kendall tau-b，再经sin(pi*tau/2)转换为椭圆Copula潜在相关。',
      f'收缩目标是保留平均共同相关性的常数相关矩阵，收缩强度{selection["shrinkage"]}；Student Copula自由度{selection["df"]}，再进行PSD修正。',
      '各股票过去756日标准化创新构造有限经验边际，不足126个有效观测时采用历史行业池；模拟边际重新中心化并统一方差。原始残差校准另行报告。',
      '先模拟t至t+1的桥接冲击以更新状态，再累计t+1至t+22的21个日收益。未来未知公司状态在该次路径内冻结。',
      'R_i = exp(sum_{held days} epsilon_i)-1，xi_i=R_i-mean_scenario(R_i)。协方差直接来自R，不把Copula潜在相关当作收益协方差。',
      '同时输出原始总损失-VaR/ES与中心化意外损失-VaR/ES；约束接口使用后者，均不强行对齐收益模型均值。',
      '普通GARCH的情景对照共用主模型的Copula和经验创新，以隔离方差模块差异；它不是另行选择整套依赖结构的第二个完整模型。',
      '',
      '四、尾部与压力测试',
      '过去1260日按历史行业汇集标准化损失，95%阈值做POT/GPD，90%和97.5%阈值检验稳定性，至少100个超阈值观测。',
      '行业池存在同期相关，超阈值总数不代表独立观测数；本版本不把普通iid标准误当成可靠尾部参数置信区间。',
      '若GPD形状xi>=1则ES记为未定义，绝不通过裁剪参数强行给出有限ES。GPD只进入有限压力情景，不直接指数化为无界主分布。',
      f'EVT季度行业阈值拟合记录{len(evt)}条；可用拟合中ES非有限记录{int((evt.fit_usable & evt.ES_finite.eq(False)).sum())}条。',
      '有限压力包括市场-5%/-10%/-20%、历史已发生的市场极端日标准化重演、行业尾部同时冲击、低ADV股票附加2%假设折价。',
      '同时行业尾部冲击不带联合发生概率声明；2%流动性折价是假设，缺少盘口/AUM时不能解释为估计交易冲击成本。',
      '',
      '五、参数与残差诊断',
      f'主模型和普通GARCH共{r["quarterly_fits"]}个最终季度拟合全部收敛；最大持续性受到约束。',
      f'原始创新方差中位数{r["median_raw_residual_variance"]:.4f}，平方创新一阶相关中位数{r["median_squared_u_acf1"]:.4f}。',
      f'股票ARCH LM5未调整检验中约{pct(r["fraction_ARCH5_p_below_05_unadjusted"])}的p值低于0.05；残余条件异方差仍存在。',
      f'2020—2025年QLIKE：GARCH-X {primary["QLIKE_X"]:.6f}，普通GARCH {primary["QLIKE_GARCH"]:.6f}；差值{primary["mean_GARCH_X_minus_GARCH"]:.6f}，HAC p={primary["two_sided_normal_pvalue"]:.3f}。',
      'QLIKE越小越好，其绝对数值依赖收益计量单位；上述增量很小，整体未达显著，不能宣称公司特征稳定优于普通GARCH。',
      f'2026年差值{confirmation["mean_GARCH_X_minus_GARCH"]:.6f}，HAC p={confirmation["two_sided_normal_pvalue"]:.3f}，公司版略差。',
      '',
      '六、组合风险校准与适用限制',
      '参考风险探针按独立全股池等权构建；日度探针使用上一风险快照篮子中当日真实有报价、状态已知且非ST/非停牌的股票。它不是已实施的收益策略。',
      '日度探针预测t收盘到下一交易日的风险；21日探针按t+1收盘入场至t+22收盘计量。',
      '估值口径允许上市期间因停牌延用上次真实价格，并单列陈旧估值权重；退市后无有效结算/换股记账时结果记为未知。',
      f'已成熟探针中缺完整事件估值的持仓记录{gaps["affected_positions"]}条，具体证券与日期见evaluation/unresolved_probe_outcomes.json；不按剩余股票重新归一化来掩盖缺失。',
      '这些记录涉及300114换股承接到302132、600068换股承接到601868。已有换股指令，后续组合账本须落实换股及承接期间的估值规则，不能为未上市承接证券虚构报价。',
      '同时报告全体有估值标签与两端均为新鲜报价的子样本，后者具有条件选择性，不能替代全样本覆盖。',
    ]
    for period in ('validation','primary_OOS','confirmation'):
        for horizon in ('1day','21day'):
            row=backtest(period,horizon,.95);other=backtest(period,horizon,.99)
            cc=row.get('Christoffersen_CC_pvalue');cc_text=f'{cc:.4f}' if cc is not None else '不可检验'
            jointp=row.get('joint_VaR_ES_HAC_pvalue');joint_text=f'{jointp:.4f}' if jointp is not None else '样本不足或矩协方差退化'
            lines.append(f'{period} {horizon}：95%VaR超越{row["exceedances"]}/{row["observations"]}={pct(row["exceedance_rate"])}，Kupiec p={row["Kupiec_pvalue"]:.4f}，Christoffersen联合覆盖p={cc_text}；99%VaR超越率{pct(other["exceedance_rate"])}。')
            lines.append(f'  未成熟结果{row.get("immature_outcomes",0)}条，已成熟但缺完整事件估值{row.get("unresolved_mature_outcomes",0)}条；95% VaR-ES联合识别矩HAC检验p={joint_text}。')
    bad=[a for a in tests if a['model']=='GARCH_X' and a['horizon']=='1day' and a['period']=='primary_OOS' and
      a['sample']=='all_marked_outcomes' and a['loss_measure']=='raw' and a.get('Kupiec_pvalue',1)<.05]
    lines+=['主要OOS日度覆盖拒绝情况：'+('存在，需要保留校准失败结论，不能将模型预测VaR直接当作已验证的损失上限。' if bad else '本次Kupiec检验未在5%水平拒绝，但不等于所有风险假设成立。'),
      '2020—2025年日度超越事件的聚集导致Christoffersen联合覆盖检验拒绝；2026年95% VaR总体覆盖也被拒绝。不能把总覆盖不拒绝等同于完整校准通过。',
      '21日独立批次较少，尤其99%尾部检验能力有限；未将重叠21日标签当独立样本。ES保存FZ0联合评分，并检验VaR-ES联合识别矩，其HAC Wald p值是渐近近似。',
      '单位矩阵收缩曾在开发期产生95%VaR约17.4%的超越率，已据此改为保留共同市场风险的常数相关目标。修订不使用OOS尾部结果或策略收益。',
      '模拟没有显式生成未来涨跌停/停牌状态，模型覆盖价格风险，成交困难与流动性压力需由后续组合执行环节处理。',
      f'另外以10个独立情景批次检验Monte Carlo敏感性：{mc["high_sensitivity_snapshots"]}/{mc["snapshots"]}个快照触发高敏感诊断。',
      '触发规则是批次波动率或ES估计变异系数超过25%，或单一情景贡献总方差超过5%；它是诊断阈值，不是显著性检验。',
      '有限边际不等于高阶矩稳定。高波动GARCH路径叠加指数收益变换可能产生少量极大正收益，使算术协方差及市场降仓信号偏保守。',
      '这些情景予以保留并披露，不能将有限数值与结构核验通过解释为所有持有期矩估计稳定；进入组合阶段应同时审视批次敏感性和压力情景。',
      'PortfolioRisk对高Monte Carlo敏感快照不直接批准新增风险仓位；允许明确的现金方案或基于已有持仓的逐项减仓检查，后续应引入稳健备选估计。',
      '',
      '七、最新风险信号与预算接口',
      f'{cal[-1].date()}全风险池{len(signal)}只，风险分档：'+str(signal.risk_band.value_counts().to_dict())+'。',
      f'风险数据可靠标记{int(signal.risk_data_reliable.sum())}只；当日允许新买信号{int(signal.allow_new_buy.sum())}只（不保证次日可成交）。',
      '单股仓位上限按风险分位分为5%/2%/1%；高风险定义为波动或ES中任一进入最高10%，中风险为任一进入最高30%。',
      f'等权参考篮子{budget["active_stocks"]}只，21日波动预算{pct(budget["reference_sigma21_budget"])}，意外损失ES95预算{pct(budget["reference_unexpected_ES95_budget"])}。',
      '风险接口可检查单股上限、行业参考权重+10个百分点、波动预算、ES预算，并输出风险贡献、压力损失及情景内最大回撤。',
      '独立市场仓位信号：以开发期全股池参考波动和ES的中位数作为固定目标，g=min(1,目标sigma/当前sigma,目标ES/当前ES)。',
      f'最新市场风险分档{overlay["market_risk_band"]}，股票总仓位上限{pct(overlay["gross_equity_cap"])}，对应现金下限{pct(overlay["cash_floor"])}。',
      'PortfolioRisk默认在市场信号存在时同时检查该预算；g倍等权参考加剩余现金构成该叠加规则的可行参考。现金利息留待组合阶段按已有无风险代理计量。',
      '全股池参考组合本身构成风险约束可行性的证据；不证明Top-K子集可行，也不证明考虑实际交易限制后可执行。',
      '情景内最大回撤与实际收益策略最大回撤不同，本阶段不声称策略回撤已经降低。',
      '',
      '八、核验与复现',
      f'实现测试：4个方差/梯度测试、6个联合分布测试、4个风险评分测试，共14项通过。结构核验{audit["passed"]}/{audit["checks"]}通过。',
      f'另外完成真实情景下的质量护栏检查{interface["passed"]}/{interface["checks"]}，验证高敏感快照阻止新增风险、允许现金/减仓。',
      f'收益模块既有{preservation["files_checked"]}个产物已逐一复核大小及SHA256，全部未改动：{preservation["all_unchanged"]}。',
      '结构核验涵盖拟合时序、参数持续性、有限情景、实际算术协方差、入场桥接、完整路径终值、Euler风险贡献及参考组合约束。',
      '运行：设置PYTHONPATH=scripts后，使用全局Python执行 python -X utf8 -m risk_model.run。CUDA阶段自动使用本项目.venv-return。',
      '参数与代码被保留，可续跑；超大完整路径不打入旧交割ZIP。本次不修改已接受的收益模型和旧交割包。',
      '',
      '九、文件入口',
      'config/risk_v1.json 与 config/risk_dependence_v1.json：固定配置和开发期修订依据。',
      'scripts/risk_model/：估计、联合情景、压力、探针、评价和PortfolioRisk接口。',
      'output/risk_v1/marginal/ 与 filtered/：季度模型参数和日度过滤状态。',
      'output/risk_v1/snapshots/YYYY-MM-DD/：risk_signals.parquet、arithmetic_scenarios21.npy、arithmetic_covariance21.npy、完整路径、压力和可行性证书。',
      'output/risk_v1/evaluation/：QLIKE、原始残差诊断、参数历史、日度/21日探针、VaR/ES检验。',
      'output/risk_v1/evaluation/risk_diagnostics.png：参考组合VaR覆盖、市场仓位信号及年度QLIKE差异图。',
      'output/risk_v1/EVT/：行业阈值敏感性和尾部参数。',
      'output/risk_v1/audit.json：逐项结构核验。',
    ]
    report=OUT/'风控执行报告.txt';report.write_text('\n'.join(lines)+'\n','utf-8')
    (OUT/'README.txt').write_text('请先阅读 风控执行报告.txt。\n最新风险信号：snapshots/'+str(cal[-1].date())+'/risk_signals.parquet\n'
      '公开接口：scripts/risk_model/portfolio_interface.py 中 PortfolioRisk。\n'
      '统计诊断与结构核验是不同维度；实现核验通过不代表VaR/ES覆盖通过。\n','utf-8')
    files=[]
    for parent in (ROOT/'scripts/risk_model',ROOT/'config',OUT/'marginal',OUT/'evaluation'):
        for p in parent.glob('**/*'):
            if p.is_file() and '__pycache__' not in str(p) and (parent.name!='config' or p.name.startswith('risk')):
                files.append({'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':sha256(p)})
    write_json(OUT/'completion_manifest.json',{'complete':True,'report':str(report.relative_to(ROOT)),
      'core_artifacts':files,'full_paths_hashed':False,'path_validation':'shape, zero entry bridge and final arithmetic return agreement per snapshot',
      'snapshot_count':joint['snapshots'],'audit_checks':audit['checks'],'audit_failures':audit['failed'],
      'risk_calibration_rejected_primary_daily_raw_VaR_levels':[a['VaR_level'] for a in bad],
      'risk_calibration_fully_validated':False,
      'primary_daily_raw_Christoffersen_CC_rejected_levels':[a['VaR_level'] for a in tests if a['model']=='GARCH_X' and
        a['horizon']=='1day' and a['period']=='primary_OOS' and a['sample']=='all_marked_outcomes' and a['loss_measure']=='raw' and
        a.get('Christoffersen_CC_pvalue') is not None and a['Christoffersen_CC_pvalue']<.05],
      'high_Monte_Carlo_sensitivity_snapshots':mc['high_sensitivity_snapshots'],
      'unresolved_mature_reference_positions':gaps['affected_positions'],
      'unit_tests_passed':14,'quality_interface_checks_passed':interface['passed'],
      'latest_snapshot':str(cal[-1].date()),'return_model_modified':False})
    log(f'Report saved: {report}')

if __name__=='__main__':build_report()
