"""Replot the completed comparison from compact saved tables; no models or tests rerun."""
from pathlib import Path
import sys,json,argparse
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/analysis')]
import pandas as pd
import report_linear_history as r
parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,default=r.OUT);parser.add_argument('--destination',type=Path);args=parser.parse_args()
source=args.source.resolve()/'evaluation';r.OUT=(args.destination or args.source).resolve();r.OUT.mkdir(exist_ok=True);(r.OUT/'figures').mkdir(exist_ok=True);r.apply_style()
read=lambda p:json.loads(p.read_text('utf-8'))
summary=read(source/'prediction_summary.json');tests=read(source/'paired_prediction_tests.json')
daily={(p,m):pd.read_parquet(source/(p+'_'+m+'_daily.parquet')) for p in r.PERIODS for m in r.NAMES}
quintiles={(p,m):pd.read_parquet(source/(p+'_'+m+'_quintiles.parquet')) for p in r.PERIODS for m in r.NAMES}
annual=pd.read_csv(source/'annual_prediction_metrics.csv');increment=pd.read_parquet(source/'incremental_IC_daily.parquet')
r.prediction_plots(summary,daily,quintiles,annual,increment,tests)
perf=pd.read_csv(source/'portfolio_metrics.csv');navs={m:pd.read_csv(source/(m+'_daily_ledger.csv'),parse_dates=['date']) for m in ['STOCK_JEPA','LinearHistory','LinearHistoryRank']}
pair=pd.read_csv(source/'paired_daily_portfolio.csv',parse_dates=['date']);r.portfolio_plots(perf,navs,pair,read(source/'paired_portfolio_tests.json'))
(r.OUT/'figure_catalog.json').write_text(json.dumps(r.FIGURES,indent=2),'utf-8')
print('Regenerated',len(r.FIGURES),'combined figures and',sum(len(f['panels']) for f in r.FIGURES),'standalone panels')
