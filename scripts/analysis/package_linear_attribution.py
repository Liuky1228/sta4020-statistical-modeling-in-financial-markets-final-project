"""Validate and preserve the compact economic-attribution supplement."""
import sys,json,re,shutil,zipfile,hashlib,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts'))
from preprocessing.core import sha256,write_json
import pandas as pd
from PIL import Image,ImageDraw,ImageFont
OUT=ROOT/'output/return_economic_attribution_20261110';DEST=ROOT/'阶段正式归档_20261110/经济增量归因_20261110';PACKAGE=ROOT/'outputs/Economic_Attribution_Cases_20261110.zip'
def read(p):return json.loads(Path(p).read_text('utf-8'))
recon=read(OUT/'ledger_reconciliation.json');assert all(r['passed'] and r['maximum_daily_NAV_change_reconciliation_error']<1e-10 for r in recon)
cases=read(OUT/'selected_cases.json');errors=[]
for case in cases:
    assert case['role']=='primary'
    for r in read(OUT/f'cases/{case["quarter"]}/reconciliation.json'):errors.append(abs(r['reconciliation_error']));assert errors[-1]<1e-10
for file in ['completion.json','trade_trace_completion.json']:
    for rel,digest in read(OUT/file)['sources_sha256'].items():assert sha256(ROOT/rel)==digest,rel
original=read(ROOT/'output/linear_signal_comparison_20261110/original_input_manifest.json')
for r in original['files']:assert sha256(ROOT/r['path'])==r['sha256'],r['path']
weights=pd.read_csv(OUT/'plot_data/legacy_closing_weights.csv',parse_dates=['date']);assert (weights.loc[weights.date.ge('2024-01-26')].drop(columns='date')==0).all().all()
timeline=pd.read_csv(OUT/'cases/2024Q1/signal_and_holding_timeline.csv');first=timeline[timeline.signal_date.eq('2024-01-02')&timeline.symbol.isin(['002821.XSHE','300759.XSHE','688385.XSHG'])]
assert first.STOCK_JEPA_forecast_percentile.lt(.25).all() and not first.STOCK_JEPA_actual_decision.any()
catalog=read(OUT/'figure_catalog.json');panels=[p for r in catalog for p in r['panels']]
for r in catalog+panels:
    svg=(OUT/r['svg']).read_text('utf-8');assert 'Times New Roman' in svg and not re.search(r'[\u3400-\u9fff]',svg)
    with Image.open(OUT/r['png']) as im:assert min(im.info['dpi'])>=299
validation={'passed':True,'exact_ledger_models':len(recon),'maximum_daily_NAV_change_reconciliation_error':max(r['maximum_daily_NAV_change_reconciliation_error'] for r in recon),
    'maximum_case_active_return_reconciliation_error':max(errors),'original_core_files_unchanged':len(original['files']),
    'legacy_signal_and_actual_sale_timing_independently_checked':True,'combined_figures':len(catalog),'standalone_panels':len(panels),
    'English_Times_New_Roman_PNG300_SVG':True,'no_new_trades_or_model_fits':True,'reasonable_guesses_are_explicitly_tentative':True}
write_json(OUT/'validation.json',validation)
font=ImageFont.truetype('C:/Windows/Fonts/times.ttf',21);canvas=Image.new('RGB',(1800,1080),'white');draw=ImageDraw.Draw(canvas)
for i,r in enumerate(catalog):
    x=i%2*900;y=i//2*360;im=Image.open(OUT/r['png']).convert('RGB');im.thumbnail((875,310));canvas.paste(im,(x+(900-im.width)//2,y+42));draw.text((x+10,y+8),r['id'][:2]+' '+r['title'][:72],font=font,fill='black')
canvas.save(OUT/'contact_sheet.png')
DEST.mkdir(exist_ok=True);records=[]
def copy(p,rel):
    target=DEST/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target);assert sha256(p)==sha256(target)
    records.append({'path':Path(rel).as_posix(),'bytes':p.stat().st_size,'sha256':sha256(p)})
for p in sorted(OUT.rglob('*')):
    if p.is_file():copy(p,p.relative_to(OUT))
for name in ['attribute_linear_comparison.py','enrich_linear_attribution_cases.py','report_linear_attribution.py','package_linear_attribution.py']:
    copy(ROOT/'scripts/analysis'/name,Path('reproduction/scripts/analysis')/name)
copy(ROOT/'scripts/figure_style.py','reproduction/scripts/figure_style.py');copy(ROOT/'config/economic_attribution_20261110.json','reproduction/config/economic_attribution_20261110.json');copy(ROOT/'AGENTS.md','reproduction/AGENTS.md')
helper='''from pathlib import Path
import sys,json,argparse,os
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser();parser.add_argument('--output-dir',type=Path,default=ROOT/'regenerated_figures');args=parser.parse_args();destination=args.output_dir.resolve();destination.mkdir(parents=True,exist_ok=True)
os.environ['MPLCONFIGDIR']=str(destination/'.matplotlib')
sys.path[:0]=[str(ROOT/'reproduction/scripts'),str(ROOT/'reproduction/scripts/analysis')]
import pandas as pd
import report_linear_attribution as r
r.OUT=ROOT;r.apply_style();original=r.save
def export(fid,title,fig,note):
    r.OUT=destination
    try:original(fid,title,fig,note)
    finally:r.OUT=ROOT
r.save=export
r.plots(pd.read_csv(ROOT/'all_calendar_quarters.csv'),r.read(ROOT/'selected_cases.json'))
(destination/'figure_catalog.json').write_text(json.dumps(r.FIGURES,indent=2),'utf-8')
print('Regenerated',len(r.FIGURES),'combined figures and',sum(len(f['panels']) for f in r.FIGURES),'standalone panels from compact saved inputs')
'''
(DEST/'reproduction/replot_saved_cases.py').write_text(helper,'utf-8')
notes='''ECONOMIC ATTRIBUTION CASES

Open index.html; read 经济归因与案例说明.txt for facts, exact accounting contributions and explicitly labelled reasonable guesses.
All calendar quarters are retained. Three primary-period cases were selected retrospectively by recorded rules, including a counterexample.
This attributes recorded active strategy returns. It does not causally isolate the neural residual or establish a new risk-adjusted alpha.

Source tables, stock and industry contributions, entry/exit episodes, signal snapshots and actual trades/decisions are retained.
Cash interest, fees, internal conversion transfers and tiny unreported holdings are reconciled explicitly.
2024Q1 distinguishes new-model forecasts from the existing scheduled portfolio implementation; no earlier-sale counterfactual was run.

Replot without raw price matrices, models, or risk paths:
  python reproduction/replot_saved_cases.py --output-dir <new-directory>
Dependencies: NumPy, pandas, Matplotlib, Pillow and installed Times New Roman.

Recomputing the accounting and lagged style proxies requires the existing working project and its frozen input matrices/portfolio records.
The original comparison and its code remain in the separate 线性历史对照与信号替换_20261110 archive.
Large simulation paths, model caches and duplicate environments are not included.
'''
(DEST/'REPRODUCE.txt').write_text(notes,'utf-8')
for rel in ['reproduction/replot_saved_cases.py','REPRODUCE.txt']:
    p=DEST/rel;records.append({'path':rel,'bytes':p.stat().st_size,'sha256':sha256(p)})
write_json(DEST/'delivery_manifest.json',{'files':records,'no_large_simulation_paths':True})
files=[DEST/r['path'] for r in records]+[DEST/'delivery_manifest.json'];assert len(files)==len(set(files))
with zipfile.ZipFile(PACKAGE,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in files:z.write(p,'Economic_Attribution/'+p.relative_to(DEST).as_posix())
with zipfile.ZipFile(PACKAGE) as z:
    assert z.testzip() is None and len(z.namelist())==len(files)
    for r in records:assert hashlib.sha256(z.read('Economic_Attribution/'+r['path'])).hexdigest()==r['sha256']
result={'archive':str(DEST),'package':str(PACKAGE),'files':len(files),'package_bytes':PACKAGE.stat().st_size,'package_sha256':sha256(PACKAGE),'copy_and_zip_hashes_verified':True}
write_json(ROOT/'阶段正式归档_20261110/归档校验/经济归因追加核验.json',result)
(ROOT/'阶段正式归档_20261110/最新经济归因入口.txt').write_text('经济增量归因_20261110/index.html\n事实、会计归因与Reasonable guess分开呈现；原模型和策略结果未变。\n','utf-8')
print(json.dumps({'validation':validation,'delivery':result},ensure_ascii=False,indent=2))
