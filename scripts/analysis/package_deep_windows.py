"""Compact delivery: inference weights, forecasts, ledgers, charts and reproducible code."""
import sys,json,shutil,hashlib,zipfile,subprocess,importlib.metadata as md
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts'))
import torch
from preprocessing.core import sha256,write_json
from PIL import Image,ImageDraw,ImageFont
OUT=ROOT/'output/deep_window_comparison_20261110'
DEST=ROOT/'阶段正式归档_20261110/深度学习训练窗口比较_20261110'
PACKAGE=ROOT/'outputs/Deep_Training_Window_Comparison_20261110.zip'
def read(p):return json.loads(Path(p).read_text('utf-8'))

def main():
    validation=read(OUT/'validation.json');assert validation['passed'];DEST.mkdir(exist_ok=True)
    catalog=read(OUT/'figure_catalog.json');font=ImageFont.truetype('C:/Windows/Fonts/times.ttf',21)
    canvas=Image.new('RGB',(1800,2160),'white');draw=ImageDraw.Draw(canvas)
    for i,r in enumerate(catalog):
        x=i%2*900;y=i//2*360;im=Image.open(OUT/r['png']).convert('RGB');im.thumbnail((875,310));canvas.paste(im,(x+(900-im.width)//2,y+42));draw.text((x+10,y+8),r['id'][:2]+' '+r['title'][:67],font=font,fill='black')
    canvas.save(OUT/'contact_sheet.png');records=[]
    def copy(p,rel):
        q=DEST/rel;q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q);assert sha256(p)==sha256(q)
        records.append({'path':Path(rel).as_posix(),'bytes':q.stat().st_size,'sha256':sha256(q)})
    for p in sorted(OUT.rglob('*')):
        if not p.is_file():continue
        rel=p.relative_to(OUT)
        if 'scratch_shared_risk_cache' in rel.parts or 'encoded' in rel.parts or p.suffix=='.pt':continue
        if rel.as_posix() in ['replot_validation.json','replot_check.log']:continue
        copy(p,rel)
    for model in ['Expanding','Rolling8','Rolling5']:
        source=ROOT/'output/return_v1' if model=='Expanding' else OUT/'returns'/model
        for year in range(2018,2027):
            for stage,epoch in [('S2',1),('S3',2)]:
                p=source/f'models/{year}/{stage}_epoch{epoch}.pt';ck=torch.load(p,map_location='cpu',weights_only=False)
                keep={k:ck[k] for k in ['model','mean','std','config_sha256','training','metrics'] if k in ck}
                keep.update({'source_training_checkpoint_sha256':sha256(p),'inference_only':True,'stage':stage,'epoch':epoch,
                    'optimizer_and_RNG_states_omitted_from_delivery':True})
                q=DEST/f'inference_weights/{model}/{year}/{stage}_epoch{epoch}.pt';q.parent.mkdir(parents=True,exist_ok=True);torch.save(keep,q)
                verify=torch.load(q,map_location='cpu',weights_only=False)
                assert all(torch.equal(v,verify['model'][k]) for k,v in ck['model'].items())
                records.append({'path':q.relative_to(DEST).as_posix(),'bytes':q.stat().st_size,'sha256':sha256(q),'source_checkpoint_sha256':sha256(p)})
                del ck,keep,verify
            if model=='Expanding':
                copy(ROOT/f'data/processed_v1/scalers/S2_{year}.json',f'inference_weights/Expanding/{year}/S2_scaler.json')
                copy(source/f'models/{year}/P16_coordinates.json',f'inference_weights/Expanding/{year}/P16_coordinates.json')
        if model=='Expanding':
            copy(source/'locked_selection.json','inference_weights/Expanding/locked_selection.json')
            for year in range(2018,2027):
                for sub in ['signals','predictions']:copy(source/f'{sub}/{sub}_{year}.parquet',f'baseline_returns/{sub}/{sub}_{year}.parquet')
    for group in ['preprocessing','return_model','risk_model','portfolio_model']:
        for p in sorted((ROOT/'scripts'/group).glob('*.py')):copy(p,Path('reproduction/scripts')/group/p.name)
    for p in sorted((ROOT/'output/return_v1/priors').glob('ridge_*.npz')):copy(p,Path('frozen_S1/coefficients')/p.name)
    copy(ROOT/'output/return_v1/priors/manifest.json','frozen_S1/manifest.json')
    for p in sorted((ROOT/'data/processed_v1/scalers').glob('S1_*.json')):copy(p,Path('frozen_S1/scalers')/p.name)
    for p in sorted((ROOT/'output/risk_v1/marginal').glob('*/*.json')):copy(p,Path('frozen_risk_parameters/marginal')/p.parent.name/p.name)
    copy(ROOT/'output/risk_v1/marginal_complete.json','frozen_risk_parameters/marginal_complete.json')
    for name in ['run_deep_rolling_windows.py','backtest_deep_windows.py','report_deep_windows.py','audit_deep_windows.py','package_deep_windows.py']:
        copy(ROOT/'scripts/analysis'/name,Path('reproduction/scripts/analysis')/name)
    for name in ['figure_style.py','stage_review.py']:copy(ROOT/'scripts'/name,Path('reproduction/scripts')/name)
    for p in (ROOT/'config').glob('*.json'):copy(p,Path('reproduction/config')/p.name)
    copy(ROOT/'AGENTS.md','reproduction/AGENTS.md')
    for name in ['deep_rolling_training.log','deep_rolling_backtest_Rolling8.log','deep_rolling_backtest_Rolling5.log']:
        p=ROOT/'output'/name
        if p.exists():copy(p,Path('logs')/name)
    helper='''from pathlib import Path
import sys,os,argparse,json
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser();parser.add_argument('--output-dir',type=Path,default=ROOT/'regenerated_figures');args=parser.parse_args()
destination=args.output_dir.resolve();destination.mkdir(parents=True,exist_ok=True);os.environ['MPLCONFIGDIR']=str(destination/'.matplotlib')
sys.path[:0]=[str(ROOT/'reproduction/scripts'),str(ROOT/'reproduction/scripts/analysis')]
import pandas as pd
import report_deep_windows as r
r.OUT=ROOT;r.apply_style();original=r.save
def save(fid,title,fig,note):
    r.OUT=destination
    try:original(fid,title,fig,note)
    finally:r.OUT=ROOT
r.save=save
e=ROOT/'evaluation'
read=lambda name:json.loads((e/name).read_text('utf-8'))
navs={m:pd.read_csv(e/(m+'_daily_ledger.csv'),parse_dates=['date']) for m in r.MODELS}
r.plots(read('prediction_summary.json'),read('paired_prediction_tests.json'),pd.read_csv(e/'daily_prediction_metrics.csv',parse_dates=['decision_date']),pd.read_csv(e/'daily_prediction_quintiles.csv'),pd.read_csv(e/'annual_prediction_metrics.csv'),pd.read_csv(e/'annual_training_windows.csv'),pd.read_csv(e/'portfolio_metrics.csv'),navs,pd.read_csv(e/'rebalance_counts.csv'),read('paired_portfolio_tests.json'))
(destination/'figure_catalog.json').write_text(json.dumps(r.FIGURES,indent=2),'utf-8')
print('Replotted',len(r.FIGURES),'combined figures and',sum(len(f['panels']) for f in r.FIGURES),'standalone panels')
'''
    (DEST/'reproduction/replot_saved_windows.py').write_text(helper,'utf-8')
    notes='''DEEP TRAINING WINDOW COMPARISON

Open index.html and read 训练窗口实验汇报.txt. Development, primary test and 2026 confirmation are separate.
This is the current figure set for this window experiment. Earlier project snapshots and reporting supplements remain intact.
Only S2/S3 training origins roll. S1 remains the original expanding, historically out-of-year financial prior.
All annual labels are matured before each forecast year. Same network, 126-day contexts, 21-day arithmetic targets, annual refits, original epochs and update caps.
Fixed GARCH-X, risk aversion 2, constraints, transaction costs and execution policy. Same development-only alpha calibration rule.
8-year forecasts in 2018-2020 reuse the identical original training sets and normalizers after hash checks.
Chronological training isolation does not make this post-hoc research comparison an untouched holdout. One seed; no search-adjusted significance.

COMPACT CONTENTS
Saved forecasts/signals, inference-only neural weights, scalers and training-row manifests; actual NAV/holdings/trades/decisions;
daily and annual diagnostics; paired uncertainty; English Times New Roman PNG300+editable SVG, combined and separate panels;
source hashes, audits, frozen configs and source code. Optimizer/RNG resume states remain in the working project checkpoints.
Large encoded arrays, common risk scenarios and raw market matrices are excluded. No existing environment or original cache was removed.

REPLOT WITHOUT RAW DATA OR MODEL EXECUTION
python reproduction/replot_saved_windows.py --output-dir <new-directory>
Requires NumPy, pandas, SciPy, Matplotlib, Pillow and Times New Roman. No model retraining or trades are performed.

FULL RECOMPUTATION IN THE EXISTING WORKING PROJECT
.venv-return/Scripts/python.exe -X utf8 scripts/analysis/run_deep_rolling_windows.py --windows 8 5
python -X utf8 scripts/analysis/backtest_deep_windows.py
.venv-return/Scripts/python.exe -X utf8 scripts/analysis/report_deep_windows.py
.venv-return/Scripts/python.exe -X utf8 scripts/analysis/audit_deep_windows.py
Uses original_input_manifest.json and fixed_protocol.json for original local paths and hashes.
Training requires the retained raw matrices, frozen S1 priors, CUDA runtime and the original Python environment.
Portfolio simulation requires the retained quarterly risk fits/filtered states, original corporate-action instructions and original portfolio modules.
Source code is supplied under reproduction; commands above assume those scripts are installed in the original project structure.
Inference weights reproduce final inference; optimizer states are intentionally absent from this compact package.
'''
    (DEST/'REPRODUCE.txt').write_text(notes,'utf-8')
    packages={}
    for name in ['torch','numpy','pandas','scipy','matplotlib','Pillow','pyarrow']:
        try:packages[name]=md.version(name)
        except md.PackageNotFoundError:packages[name]=None
    write_json(DEST/'reproduction/report_environment.json',{'python':sys.version,'executable':sys.executable,'packages':packages})
    for rel in ['reproduction/replot_saved_windows.py','REPRODUCE.txt','reproduction/report_environment.json']:
        p=DEST/rel;records.append({'path':rel,'bytes':p.stat().st_size,'sha256':sha256(p)})
    replot=ROOT/'output/deep_window_replot_QA_20261110';log=OUT/'replot_check.log'
    with log.open('w',encoding='utf-8') as stream:
        subprocess.run([sys.executable,'-X','utf8',str(DEST/'reproduction/replot_saved_windows.py'),'--output-dir',str(replot)],stdout=stream,stderr=subprocess.STDOUT,check=True)
    comparisons=[]
    for f in catalog+[p for f in catalog for p in f['panels']]:
        a=OUT/f['png'];b=replot/f['png'];same=sha256(a)==sha256(b)
        comparisons.append({'figure':f['png'],'PNG_byte_identical':same,'original_sha256':sha256(a),'replotted_sha256':sha256(b)})
        assert same,('Independent saved-data replot mismatch',f['png'])
    write_json(OUT/'replot_validation.json',{'passed':True,'raw_data_and_models_unused':True,'PNG_count':len(comparisons),'figures':comparisons})
    copy(OUT/'replot_validation.json','replot_validation.json');copy(log,'replot_check.log')
    assert len(records)==len({r['path'] for r in records})
    write_json(DEST/'delivery_manifest.json',{'files':records,'no_large_simulation_paths':True,'inference_weights_equal_original_tensor_values':True})
    files=[DEST/r['path'] for r in records]+[DEST/'delivery_manifest.json']
    with zipfile.ZipFile(PACKAGE,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:z.write(p,'Deep_Training_Windows/'+p.relative_to(DEST).as_posix())
    with zipfile.ZipFile(PACKAGE) as z:
        assert z.testzip() is None and len(z.namelist())==len(files)
        for r in records:assert hashlib.sha256(z.read('Deep_Training_Windows/'+r['path'])).hexdigest()==r['sha256']
    result={'archive':str(DEST),'package':str(PACKAGE),'files':len(files),'package_bytes':PACKAGE.stat().st_size,'package_sha256':sha256(PACKAGE),'copy_and_zip_hashes_verified':True}
    write_json(ROOT/'阶段正式归档_20261110/归档校验/滚动窗口实验追加核验.json',result)
    (ROOT/'阶段正式归档_20261110/最新训练窗口实验入口.txt').write_text('深度学习训练窗口比较_20261110/index.html\n只变更S2/S3训练历史；原项目及历史补充均完整保留。\n','utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
