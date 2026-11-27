"""Archive compact fitted-model and report deliverables, omitting scenario caches."""
import sys,json,shutil,hashlib,zipfile,re,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts'))
from preprocessing.core import sha256,write_json
OUT=ROOT/'output/linear_signal_comparison_20261110';LINEAR=ROOT/'output/return_linear_history_v1_20261110'
DEST=ROOT/'阶段正式归档_20261110/线性历史对照与信号替换_20261110'
PACKAGE=ROOT/'outputs/Deep_vs_History_Linear_20261110.zip'

checks=json.loads((OUT/'validation.json').read_text('utf-8'));assert checks['passed']
real=json.loads((LINEAR/'real_input_forecast_validation.json').read_text('utf-8'));assert real['passed'] and real['all_six_model_year_cases_checked']
from PIL import Image,ImageDraw,ImageFont
catalog=json.loads((OUT/'figure_catalog.json').read_text('utf-8'));panels=[p for r in catalog for p in r['panels']]
for r in catalog+panels:
    svg=(OUT/r['svg']).read_text('utf-8');assert 'Times New Roman' in svg and not re.search(r'[\u3400-\u9fff]',svg)
    with Image.open(OUT/r['png']) as im:assert min(im.info['dpi'])>=299
write_json(OUT/'format_validation.json',{'combined_figures':len(catalog),'standalone_panels':len(panels),'all_png_300dpi':True,
    'all_svg_English_Times_New_Roman':True,'each_combined_panel_saved_separately':True})
font=ImageFont.truetype('C:/Windows/Fonts/times.ttf',22)
for offset in [0,6]:
    subset=catalog[offset:offset+6];canvas=Image.new('RGB',(1800,340*math.ceil(len(subset)/2)),'white');draw=ImageDraw.Draw(canvas)
    for i,r in enumerate(subset):
        x=(i%2)*900;y=(i//2)*340;im=Image.open(OUT/r['png']).convert('RGB');im.thumbnail((880,290));canvas.paste(im,(x+(900-im.width)//2,y+37));draw.text((x+14,y+8),r['id'][:2]+' '+r['title'],font=font,fill='black')
    canvas.save(OUT/f'contact_sheet_{offset//6+1:02d}.png')
DEST.mkdir(exist_ok=True);records=[]
def copy(src,relative):
    target=DEST/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,target)
    assert sha256(src)==sha256(target)
    records.append({'path':Path(relative).as_posix(),'bytes':src.stat().st_size,'sha256':sha256(src),'source':str(src)})
for p in sorted(OUT.rglob('*')):
    if not p.is_file() or 'scratch_shared_risk_cache' in p.parts:continue
    copy(p,p.relative_to(OUT))
for p in sorted(LINEAR.glob('*.json')):copy(p,Path('linear_model')/p.name)
selected={json.loads((LINEAR/f).read_text('utf-8'))['lambda'] for f in ['locked_selection.json','ranking_selection.json']}
for folder in ['signals','signals_rank','predictions','predictions_rank']:
    for p in sorted((LINEAR/folder).glob('*.parquet')):copy(p,Path('linear_model')/folder/p.name)
for p in sorted((LINEAR/'models').rglob('*')):
    if not p.is_file():continue
    if p.name=='predictions.parquet':continue  # selected predictions already retained once
    copy(p,Path('linear_model')/p.relative_to(LINEAR))
for folder in ['analysis','preprocessing','return_model','portfolio_model','risk_model']:
    for p in (ROOT/'scripts'/folder).glob('*.py'):
        if folder=='analysis' and 'linear' not in p.name:continue
        copy(p,Path('reproduction/scripts')/folder/p.name)
copy(ROOT/'scripts/figure_style.py','reproduction/scripts/figure_style.py');copy(ROOT/'AGENTS.md','reproduction/AGENTS.md')
copy(ROOT/'scripts/stage_review.py','reproduction/scripts/stage_review.py')
for p in (ROOT/'config').glob('*.json'):
    if p.name.startswith('linear_history') or p.name in ['return_v1.json','portfolio_v1.json','risk_v1.json','figure_style.json']:copy(p,Path('reproduction/config')/p.name)
for year in range(2018,2027):
    for stage in ['S2','S3']:copy(ROOT/f'data/processed_v1/scalers/{stage}_{year}.json',Path('linear_model/scalers')/f'{stage}_{year}.json')
copy(ROOT/'data/processed_v1/feature_metadata.json','linear_model/feature_metadata.json')
replot='''from pathlib import Path
import sys,json,argparse,os
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser();parser.add_argument('--output-dir',type=Path,default=ROOT/'regenerated_figures');args=parser.parse_args()
os.environ['MPLCONFIGDIR']=str(args.output_dir.resolve()/'.matplotlib')
sys.path[:0]=[str(ROOT/'reproduction/scripts'),str(ROOT/'reproduction/scripts/analysis')]
import pandas as pd
import report_linear_history as r
source=ROOT/'evaluation';r.OUT=args.output_dir.resolve();r.OUT.mkdir(parents=True,exist_ok=True);(r.OUT/'figures').mkdir(exist_ok=True);r.apply_style()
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
'''
(DEST/'reproduction/replot_saved_results.py').write_text(replot,'utf-8')
notes='''DELIVERY AND REPRODUCTION

Open index.html for all combined figures and separately saved panels.
Read 执行汇报.txt for the result interpretation and limitations.
evaluation/ contains prediction tables, date-paired tests, portfolio summaries and ledgers.
portfolios/ contains executed positions, trades, decisions, risk records and signal calibration.
linear_model/ contains both development selections, annual coefficients, forecasts, signals and transform metadata.

Replotting requires NumPy, pandas, PyArrow, SciPy, Matplotlib, Pillow and Times New Roman.
Run: python reproduction/replot_saved_results.py
This uses only the saved compact tables and produces regenerated_figures/.

Full model fitting requires the original working data/processed_v1 matrices, frozen S1 priors,
and the original CUDA Python environment. They are referenced by path and hashes, not duplicated here.
The original workspace has two interpreters: .venv-return/Scripts/python.exe (CUDA fit and figures)
and python on PATH (Numba/OSQP portfolio engine). Exact package versions are in the two environment JSON files.

Fresh experiment order in the original workspace (CUDA means .venv-return/Scripts/python.exe):
  CUDA scripts/analysis/fit_linear_history.py --smoke-test
  CUDA scripts/analysis/fit_linear_history.py --development-only
  CUDA scripts/analysis/extend_linear_history_development.py
  CUDA scripts/analysis/fit_linear_history_rank.py --lock-only
  CUDA scripts/analysis/fit_linear_history.py
  CUDA scripts/analysis/fit_linear_history_rank.py
  python scripts/analysis/backtest_linear_history.py --model all
  CUDA scripts/analysis/validate_linear_history_real_data.py
  CUDA scripts/analysis/report_linear_history.py

For this already-completed experiment, retain the saved selection JSON files and skip development
retuning. The extension script intentionally refuses to retune once new OOS model directories exist.
New window experiments must use new versioned destinations rather than overwriting these results.

Large GARCH scenario caches and simulated paths are excluded. Original deep weights and
the original project archive remain intact. The working environments have not been changed.
The study uses chronological forecasts, but was designed after old test outcomes were seen.
'''
(DEST/'REPRODUCE.txt').write_text(notes,'utf-8')
for name in ['reproduction/replot_saved_results.py','REPRODUCE.txt']:
    p=DEST/name;records.append({'path':name,'bytes':p.stat().st_size,'sha256':sha256(p),'source':'generated delivery helper'})
write_json(DEST/'delivery_manifest.json',{'files':records,'scenario_caches_included':False,'selected_penalties':sorted(selected)})
files=[DEST/r['path'] for r in records]+[DEST/'delivery_manifest.json']
assert len(files)==len(set(files))
with zipfile.ZipFile(PACKAGE,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in files:z.write(p,'Deep_vs_History_Linear/'+p.relative_to(DEST).as_posix())
with zipfile.ZipFile(PACKAGE) as z:
    assert z.testzip() is None
    for record in records:assert hashlib.sha256(z.read('Deep_vs_History_Linear/'+record['path'])).hexdigest()==record['sha256']
result={'archive':str(DEST),'package':str(PACKAGE),'files':len(files),'logical_bytes':sum(p.stat().st_size for p in files),
        'package_bytes':PACKAGE.stat().st_size,'package_sha256':sha256(PACKAGE),'copy_and_zip_SHA256_verified':True}
write_json(ROOT/'阶段正式归档_20261110/归档校验/线性历史对照追加核验.json',result)
(ROOT/'阶段正式归档_20261110/最新线性对照入口.txt').write_text('最新线性对照与信号替换结果：线性历史对照与信号替换_20261110/index.html\n保留原历史结果；本目录为新增实验，不覆盖原结论。\n','utf-8')
print(json.dumps(result,ensure_ascii=False,indent=2))
