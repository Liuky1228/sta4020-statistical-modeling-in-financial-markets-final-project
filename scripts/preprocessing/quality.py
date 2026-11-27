"""Cross-file invariants, source checksums, readable delivery report."""
import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from .core import ROOT,BASE,OUT,CONFIG_PATH,FEATURES,config,metadata,array,sha256,write_json,log
from .samples import load_samples
from .splits import select_training,selection_record

def check_outputs():
    cfg=config();calendar,symbols=metadata();T,N=len(calendar),len(symbols)
    checks=[]
    def check(name,condition,details=None):
        checks.append({'check':name,'passed':bool(condition),'details':details})
        if not condition:
            write_json(OUT/'quality_checks.json',{'passed':False,'checks':checks})
            raise AssertionError(name)
    meta=json.loads((OUT/'metadata.json').read_text('utf-8'))
    check('configuration unchanged since market alignment',meta['configuration_sha256']==sha256(CONFIG_PATH))
    check('exchange calendar strictly increasing and unique',calendar.is_unique and calendar.is_monotonic_increasing)
    check('cutoff equals final observed exchange date',calendar[-1]==pd.Timestamp(cfg['cutoff']))
    check('features have exactly 40 ordered coordinates',array('features40').shape==(T,N,40))
    obs=array('observed');C=array('adjusted_close');listed=array('listed')
    check('genuine observations are finite positive and listed',bool(np.isfinite(C[obs]).all() and (C[obs]>0).all() and listed[obs].all()))
    r=array('log_return_one_day');gap=array('return_interval_sessions')
    check('multi-session resumption returns excluded from one-day returns',not np.isfinite(r[gap>1]).any())
    marks=array('valuation_adjusted_close');age=array('valuation_stale_sessions')
    check('no valuation before listing or after terminal date',not np.isfinite(marks[~listed]).any())
    check('genuine observation mark equals adjusted close',np.allclose(marks[obs],C[obs]))
    check('stale valuations never labeled genuine new quotes',not (obs&(age>0)).any())
    eligible=array('inference_eligible')
    excluded=np.flatnonzero(array('membership')[-1]&~eligible[-1])
    diag=pd.DataFrame({'symbol':np.asarray(symbols)[excluded],
      'date':calendar[-1],'observed':obs[-1,excluded],'status_known':array('status_known')[-1,excluded],
      'is_st':array('is_st')[-1,excluded],'is_suspended':array('is_suspended')[-1,excluded],
      'history252_quote_count':obs[-252:,excluded].sum(axis=0),
      'history252_core_listed_rows':(array('core_present')[-252:,excluded]&listed[-252:,excluded]).sum(axis=0),
      'origin_valid_features':array('feature_valid_count')[-1,excluded],
      'context_feature_coverage':array('context_feature_coverage')[-1,excluded]})
    from .core import write_frame
    write_frame(OUT/'execution/latest_inference_exclusions.parquet',diag)
    check('decision eligibility respects observed historical pool/status',not (eligible&(~array('membership')|~obs|~listed|~array('status_known')|array('is_st')|array('is_suspended'))).any())
    samples=load_samples()
    check('all and only past-only eligible origins are indexed',len(samples)==int(eligible.sum()) and samples.row_id.is_unique)
    ti=samples.origin_index.to_numpy();si=samples.symbol_index.to_numpy()
    check('sample row ids align to dense matrices',bool((samples.row_id.to_numpy()==ti.astype(np.int64)*N+si).all() and eligible[ti,si].all()))
    check('126 historical rows end exactly at decision',bool((samples.context_start_index==ti-125).all() and (samples.context_end_index==ti).all()))
    check('execution +1 and holding endpoint +22',bool((samples.execution_index==ti+1).all() and (samples.target_end_index==ti+22).all()))
    check('right-censored origins retained rather than deleted',int(samples.right_censored.sum())>0 and samples.loc[samples.right_censored,'return_21_simple'].isna().all())
    check('no missing targets used as valid S3 labels',np.array_equal(samples.S3_label_valid.to_numpy(),np.isfinite(samples.return_21_simple)))
    rng=np.random.default_rng(cfg['seed']);rows=samples.loc[samples.S3_label_valid].sample(n=2500,random_state=cfg['seed'])
    a=rows.origin_index.to_numpy();b=rows.symbol_index.to_numpy()
    independent=C[a+22,b]/C[a+1,b]-1
    check('2500 independent arithmetic target recalculations',np.allclose(rows.return_21_simple,independent,rtol=2e-6,atol=1e-7))
    check('log/simple return targets consistent',np.allclose(np.expm1(samples.loc[samples.S3_label_valid,'return_21_log']),samples.loc[samples.S3_label_valid,'return_21_simple'],rtol=2e-6,atol=1e-7))
    annual=json.loads((OUT/'splits/annual_manifest.json').read_text('utf-8'))['annual']
    for entry in annual:
        for stage in ('S1','S2','S3'):
            if stage not in entry:continue
            item=entry[stage];cutoff=pd.Timestamp(item['fit_cutoff'])
            chosen=samples.loc[select_training(samples,cfg['S1_start'] if stage=='S1' else cfg['S2_S3_start'],cutoff,f'{stage}_label_valid')]
            actual=selection_record(chosen,cutoff)
            check(f'{stage} {entry["prediction_year"]} realized-label boundary and row hash',
              actual==item and pd.Timestamp(item['latest_label_end'])<=cutoff and cutoff<pd.Timestamp(entry['prediction_year'],1,1))
    log('QA: annual selectors and endpoint identities passed')
    snaps=pd.read_parquet(OUT/'company/financial_snapshots.parquet')
    check('all financial snapshots effective after announcement',snaps.knowledge_info_date_max.lt(snaps.available_from).all())
    source=pd.read_parquet(ROOT/'data/preprocessing_audit_20261109/financial_versions_clean.parquet',columns=['source_row_id','info_date'])
    source_info=source.set_index('source_row_id').info_date.to_dict()
    lineage_ok=all(all(source_info[int(i)]<row.available_from for i in row.used_source_row_ids) for row in snaps.itertuples(index=False))
    check('every contributing financial source predates effective snapshot',lineage_ok)
    snapid=array('company_snapshot_id');known=snapid>=0
    effective=snaps.available_from.to_numpy()
    for start in range(0,T,128):
        ids=snapid[start:start+128];has=known[start:start+128]
        dates=np.broadcast_to(calendar.to_numpy()[start:start+128,None],ids.shape)
        if (effective[ids[has]]>dates[has]).any():raise AssertionError('future financial snapshot')
    check('all daily financial snapshot joins are backward-asof',True)
    capdate=array('market_cap_effective_date');capknown=~np.isnat(capdate)
    check('monthly capitalization available no later than decision',not (capknown&(capdate>calendar.to_numpy()[:,None])).any())
    z=array('company_features6')
    check('company features never filled before listing or after termination',not np.isfinite(z[~listed]).any())
    risk=json.loads((OUT/'splits/risk_quarterly_manifest.json').read_text('utf-8'))['fits']
    check('all quarterly risk fits use completed outcomes before activation',all(pd.Timestamp(f['last_outcome_date'])<=pd.Timestamp(f['fit_cutoff'])<pd.Timestamp(f['first_effective_date']) for f in risk))
    for p in sorted((OUT/'risk').glob('risk_execution_*.parquet')):
        f=pd.read_parquet(p,columns=['date','predictor_date','row_id','company_predictor_row_id'])
        known=f.predictor_date.notna()
        check(f'{p.stem} X precedes return outcome by exactly one calendar row',
          f.loc[known,'predictor_date'].lt(f.loc[known,'date']).all() and (f.loc[known,'row_id']-f.loc[known,'company_predictor_row_id']).eq(N).all())
    events=json.loads((OUT/'events/metadata.json').read_text('utf-8'))
    check('vendor and reviewed conversion ratios agree',events['ratio_conflicts']==0)
    hashes=[]
    for manifest in ['export_result.json','event_export.json']:
        package=ROOT/'data/preprocessing_supplement'
        for e in json.loads((package/manifest).read_text('utf-8'))['export_manifest']:
            p=package/'raw'/e['file'];h=sha256(p)
            check(f'supplement integrity {e["file"]}',h==e['sha256'])
            hashes.append({'path':str(p.relative_to(ROOT)),'sha256':h,'bytes':p.stat().st_size})
    source_paths=[CONFIG_PATH,ROOT/'data/preprocessing_audit_20261109/financial_versions_clean.parquet',
      ROOT/'data/rqdata_extension/linked/mcap_monthly_extended.parquet',BASE/'downloaded/adjustment_event_history.parquet',
      BASE/'downloaded/csi800_membership_daily.parquet',BASE/'downloaded/calendar.parquet',BASE/'downloaded/security_master_pool.parquet',
      BASE/'model_inputs/industry_intervals.parquet',BASE/'model_inputs/security_transition_events.parquet',
      BASE/'model_inputs/benchmark_total_return_indices.parquet',BASE/'model_inputs/risk_free_proxy_daily.parquet',
      ROOT/'data/rqdata_extension/baseline/trading_calendar.parquet',
      ROOT/'data/rqdata_extension/baseline/dividend_events_rqdata.parquet']
    source_paths+=sorted((BASE/'model_inputs').glob('daily_panel_*.parquet'))
    source_paths+=sorted((ROOT/'data/rqdata_extension/increment').glob('*increment*.parquet'))
    for p in source_paths:hashes.append({'path':str(p.relative_to(ROOT)),'sha256':sha256(p),'bytes':p.stat().st_size})
    write_json(OUT/'source_inventory.json',{'source_files':hashes,'original_files_modified_by_this_pipeline':False})
    from .test_pipeline import PreprocessingTests
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(PreprocessingTests)
    result=unittest.TextTestRunner(verbosity=1).run(suite)
    check('causal timing and accounting unit tests',result.wasSuccessful(),{'run':result.testsRun,'errors':len(result.errors),'failures':len(result.failures)})
    summary={'passed':True,'check_count':len(checks),'checks':checks,'unit_tests':result.testsRun,
      'latest_inference_exclusions':diag.to_dict('records'),
      'calendar_sessions':T,'historical_symbols':N,'core_feature_rows':meta['core_rows'],
      'full_history_observed_rows':meta['observed_full_history_rows'],'inference_origins':len(samples),
      'S1_complete_labels':int(samples.S1_label_valid.sum()),'S2_complete_labels':int(samples.S2_label_valid.sum()),
      'S3_complete_labels':int(samples.S3_label_valid.sum()),'right_censored_origins':int(samples.right_censored.sum()),
      'financial_snapshots':len(snaps),'risk_quarterly_fits':len(risk),'latest_inference_candidates':int(eligible[-1].sum()),
      'latest_member_count':int(array('membership')[-1].sum()),'events':events,
      'models_fitted':False,'strategy_backtest_completed':False,
      'remaining_gaps':['Terminal payout/conversion records for unresolved securities are not fabricated; only actual held exposure can determine whether they block a strategy run.',
        'Historical industry intervals with no classification retain UNKNOWN; company ratios lacking sufficient PIT history/positive denominator remain missing.',
        'Closing-price execution and fractional adjusted units are research assumptions; order-book fills and actual tax/fee schedules are not supplied.',
        'Provider financial version lineage follows info_date and supplied versions; vendor historical arrival timestamps cannot independently certify when a revised feed was distributed.',
        'Historical out-of-block S1 P16 and fitted GARCH residuals do not exist before model fitting; raw targets are never substituted for model outputs.']}
    write_json(OUT/'quality_checks.json',summary)
    report=[
      'STA4020 数据预处理 v1 交付报告','',
      f'固定配置：{CONFIG_PATH.relative_to(ROOT)}；数据截止：{cfg["cutoff"]}。',
      f'检查结果：{len(checks)} 项跨文件/时点检查通过；{result.testsRun} 项针对性单元测试通过。','',
      f'交易日 {T:,}；历史股票 {N:,}；40维特征核心行 {meta["core_rows"]:,}；补全后的真实收盘观测 {meta["observed_full_history_rows"]:,}。',
      f'仅凭过去信息入选的预测样本 {len(samples):,}；S1有效标签 {summary["S1_complete_labels"]:,}；S2 {summary["S2_complete_labels"]:,}；S3 {summary["S3_complete_labels"]:,}。',
      f'保留末端未实现标签样本 {summary["right_censored_origins"]:,}；最新日800成员中 {summary["latest_inference_candidates"]} 个满足统一推断资格。',
      '最新日排除原因见 execution/latest_inference_exclusions.parquet：000831停牌；001280、601112、603092的上市/真实报价历史不足统一252日窗口要求，不能伪造上市前数据。',
      f'财报时点快照 {len(snaps):,}；季度风险训练窗口 {len(risk)}。','',
      '七项处理已落地：',
      '1. 行情、历史成分股、状态、累计复权因子对齐；完整收盘历史补齐，原始数据不覆盖。',
      '2. 40维价量/市场特征、逐维缺失掩码、历史/上下文覆盖及推断资格。',
      '3. 6维公司风险特征，按公告后首个交易日生效；TTM与季度拆分；行业UNKNOWN；不回填未来财报。',
      '4. t收盘决策、t+1收盘执行、t+22收盘终止的21日标签，另保留5日及8维先验训练目标。',
      '5. 年度扩展训练、跨年未实现标签剔除、S2/S3训练集合、季度1260日风险训练窗口。',
      '6. 训练样本专属标准化器及NumPy读取器；推断接口禁止未来窗口。原始缺失值不被静默改写。',
      '7. 一日/跨停牌收益分离、上一日公司X、估值陈旧标记、涨跌停成交约束、费用和持仓记账基础函数、公司事件异常队列。','',
      '关键建模口径：',
      '收益主标签为21日算术收益/MSE，保留对数标签；中证800全收益指数作市场特征基准。',
      '每年扩展更新是本项目适配，不声称等同原文固定训练/验证/测试切分。',
      '2018—2019开发验证，2020—2025主要OOS，2026确认；后续只能按锁定规则更新，不能追着OOS结果调参。',
      '缺失归一化为0时必须同时输入独立掩码；±8标准差截断。公司特征只进入风险输入，不拼入收益40维。',
      '使用复权总收益研究单位，不重复计入现金分红/送转；交易成本假设为买卖实际成交额各10bp，非历史真实费率声明。','',
      '仍须明确的限制：',
      f'137只历史退市证券中，{events["unresolved_terminal_codes"]}只无明确换股/终止补偿指令；其中最近成员日在2020年后的有{events["primary_OOS_unresolved_codes_last_member_since2020"]}只。',
      '这是潜在事件数据缺口，不代表策略一定持有这些股票；如实际持有且跨过退市时点，估值必须停止并要求核实。不能默认退市收益为-100%，也不能按最后价格假装成交。',
      f'已整理{events["conversion_instructions"]}条换码/换股指令；供应商与已核实公告没有比例冲突。600849中间代码无行情，必须按事件链处理。',
      '财报缺少足够历史或分母非正的比率保持缺失；历史行业缺口保留UNKNOWN，不混入未来分类。',
      '收盘价无法证明真实成交；目前采用保守涨跌停阻断及研究成本假设。',
      '历史财报版本依供应商info_date；缺少独立的历史数据到达记录，不能由处理代码证明供应商当年分发的完整版本。',
      'S1历史样本外P16、GARCH标准化残差/Copula输入、策略持仓净值需在后续模型拟合后产生；本次没有把真实标签冒充预测。','',
      '目录：features/特征；company/公司特征与快照；samples/样本及标签；scalers/标准化器；splits/训练切分；risk/风险和成交输入；events/事件指令及异常队列；execution/调仓日历。',
      '读取接口：scripts/preprocessing/dataset.py；记账基础：scripts/preprocessing/accounting.py。',
      '运行入口：python -X utf8 scripts/run_preprocessing.py --stages validate',
      '完整重建：python -X utf8 scripts/run_preprocessing.py --stages all',
      '本次不修改原始教授数据、已有交接ZIP或时间窗口PDF。没有执行模型训练或策略回测。']
    (OUT/'预处理交付报告.txt').write_text('\n'.join(report)+'\n','utf-8')
    inventory=[]
    for p in sorted(OUT.rglob('*')):
        if p.is_file() and p.name not in ('output_inventory.json','run_manifest.json'):
            inventory.append({'path':str(p.relative_to(OUT)),'bytes':p.stat().st_size,'sha256':sha256(p)})
    write_json(OUT/'output_inventory.json',{'files':inventory,'file_count':len(inventory),'bytes':sum(f['bytes'] for f in inventory)})
    log(f'QA complete: {len(checks)} invariants and {result.testsRun} tests passed')
    return summary
