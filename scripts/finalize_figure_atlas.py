"""Verify reporting-only changes, package every figure, and append a versioned archive."""
from pathlib import Path
import ast,json,re,hashlib,zipfile,shutil,xml.etree.ElementTree as ET
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
ATLAS=ROOT/'output/figure_atlas_20261110'
HIST=ROOT/'阶段正式归档_20261110/项目'
NS={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')

catalog=json.loads((ATLAS/'figure_catalog.json').read_text('utf-8'))
assert len(catalog['figures'])==25
for r in catalog['sources']:assert sha(ROOT/r['path'])==r['sha256'],r['path']
panels=[p for r in catalog['figures'] for p in r.get('single_panels',[])]
for r in catalog['figures']+panels:
 assert r['text_audit']['font']=='Times New Roman' and not r['text_audit']['issues']
 svg=(ATLAS/r['svg']).read_text('utf-8');assert 'Times New Roman' in svg and not re.search(r'[\u3400-\u9fff]',svg),r['png']
 with Image.open(ATLAS/r['png']) as im:assert min(im.info['dpi'])>=299,r['png']
special=next(r for r in catalog['figures'] if r['id']=='25_paired_Sharpe_uncertainty')['single_panels']
assert len(special)==2 and '25a_primary_test_2020_2025' in special[0]['png'] and '25b_confirmation_2026' in special[1]['png']
display_proofs=[]
for rel in ['scripts/return_model/evaluate.py','scripts/portfolio_model/report.py','scripts/portfolio_model/full_history.py']:
 old=HIST/rel;new=ROOT/rel
 trees=[ast.parse(p.read_text('utf-8-sig')) for p in [old,new]]
 for t in trees:t.body=[n for n in t.body if not isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) or n.name!='plots']
 equal=ast.dump(trees[0],include_attributes=False)==ast.dump(trees[1],include_attributes=False)
 assert equal,rel
 display_proofs.append({'file':rel,'only_function_excluded_from_comparison':'plots','all_other_AST_identical':True,'historical_sha256':sha(old),'current_sha256':sha(new)})
math_files=['scripts/return_model/network.py','scripts/return_model/train.py','scripts/return_model/s1.py','scripts/return_model/common.py','scripts/return_model/device_data.py',
 'scripts/preprocessing/features.py','scripts/preprocessing/financial.py','scripts/preprocessing/market.py','scripts/preprocessing/samples.py','scripts/preprocessing/splits.py',
 'scripts/risk_model/marginal.py','scripts/portfolio_model/gjr.py','scripts/portfolio_model/ledger.py','scripts/portfolio_model/optimizer.py','scripts/portfolio_model/scenarios.py','scripts/portfolio_model/backtest.py','scripts/portfolio_model/core.py']
for rel in math_files:assert sha(ROOT/rel)==sha(HIST/rel),rel
model_files=[f'output/return_v1/models/{year}/{stage}.pt' for year in range(2018,2027) for stage in ['S2_epoch1','S3_epoch2']]
for rel in model_files:assert sha(ROOT/rel)==sha(HIST/rel),rel

book=ATLAS/'Backtest_Results_EN_TNR.xlsx';data=json.loads((ROOT/'output/portfolio_v1/full_history/data.json').read_text('utf-8'))
font_issues=[];max_error=0.;checked=0
with zipfile.ZipFile(book) as z:
 styles=ET.fromstring(z.read('xl/styles.xml'));fonts=[f.find('m:name',NS).attrib['val'] for f in styles.findall('m:fonts/m:font',NS)]
 xfs=styles.findall('m:cellXfs/m:xf',NS)
 if 'xl/sharedStrings.xml' in z.namelist():assert not re.search(r'[\u3400-\u9fff]',z.read('xl/sharedStrings.xml').decode('utf-8'))
 for p in z.namelist():
  if not re.fullmatch(r'xl/worksheets/sheet\d+\.xml',p):continue
  xml=ET.fromstring(z.read(p))
  for cell in xml.findall('.//m:c',NS):
   if cell.find('m:v',NS) is None and cell.find('m:is',NS) is None:continue
   style=int(cell.attrib.get('s',0));family=fonts[int(xfs[style].attrib.get('fontId',0))]
   if family!='Times New Roman':font_issues.append([p,cell.attrib['r'],family])
   assert cell.attrib.get('t')!='e'
  if p=='xl/worksheets/sheet4.xml':
   cells={c.attrib['r']:c for c in xml.findall('.//m:c',NS)}
   for i,row in enumerate(data['daily_NAV']):
    for j,model in enumerate(data['models']):
     cell=cells[f'{chr(68+j)}{i+7}'];assert cell.find('m:f',NS) is not None
     value=float(cell.find('m:v',NS).text);max_error=max(max_error,abs(value-row[model+'_linked_NAV']));checked+=1
assert not font_issues,font_issues[:8]
assert max_error<1e-9
proof={'figures_verified':25,'standalone_panels_verified':len(panels),'figure_25_primary_and_confirmation_saved_separately':True,'numerical_sources_verified_unchanged':len(catalog['sources']),'model_checkpoints_verified_unchanged':len(model_files),
       'mathematical_code_files_verified_unchanged':len(math_files),'rendering_only_code_changes':display_proofs,
       'all_PNG_300dpi':True,'all_SVG_editable_text':True,'all_figure_text_English_Times_New_Roman':True,
       'workbook_font_issues':font_issues,'workbook_NAV_values_verified':checked,'maximum_workbook_NAV_difference':max_error,
       'models_retrained':False,'forecasts_trades_or_weights_changed':False}
write(ATLAS/'format_and_data_validation.json',proof)

# Keep working aliases current; immutable historical snapshots remain intact.
work=ROOT/'outputs/full_history_20261110'
shutil.copy2(book,work/'各模型完整回测数据.xlsx')
for old,new in [('分段绩效','Period_Results'),('年度绩效','Annual_Results'),('逐日净值','Daily_NAV'),('逐日收益','Daily_Returns'),('净值曲线','Figures')]:
 shutil.copy2(work/(new+'_EN_preview.png'),work/(old+'_preview.png'))
repro=ATLAS/'reproduction';(repro/'scripts').mkdir(parents=True,exist_ok=True)
for folder in ['preprocessing','return_model','risk_model','portfolio_model']:
 target=repro/'scripts'/folder;target.mkdir(exist_ok=True)
 for p in (ROOT/'scripts'/folder).glob('*.py'):
  if folder=='return_model' and p.name not in ['__init__.py','common.py','s1.py','network.py','device_data.py','train.py','evaluate.py','audit.py','test_return.py','benchmark.py']:continue
  shutil.copy2(p,target/p.name)
for name in ['figure_style.py','build_figure_atlas.py','finalize_figure_atlas.py']:
 shutil.copy2(ROOT/'scripts'/name,repro/'scripts'/name)
shutil.copy2(ROOT/'AGENTS.md',repro/'AGENTS.md');(repro/'config').mkdir(exist_ok=True);shutil.copy2(ROOT/'config/figure_style.json',repro/'config/figure_style.json')
for p in [work/'build_workbook_en.mjs',work/'build_workbook.mjs']:
 shutil.copy2(p,repro/p.name)
readme=['REPRODUCING THE FIGURES','',
 f'All 25 report figures and {len(panels)} standalone panels are generated from the frozen, compact source_data tree. No large simulation paths or model retraining are needed.',
 'Both combined figures and self-contained individual panels are preserved in PNG and SVG. Figure 25 has named primary-test and confirmation files.',
 'Dependencies: Python with NumPy, pandas, PyArrow, SciPy, Matplotlib, Pillow, and installed Times New Roman fonts.',
 'From this atlas directory, set PYTHONPATH to reproduction/scripts and run:',
 'python reproduction/scripts/build_figure_atlas.py --source-root source_data --output-dir regenerated_figures',
 '', 'The figure atlas has no dependency on the deleted legacy simulation paths.',
 'The workbook builder additionally requires the Artifact Tool runtime used in the original workspace. It consumes the original full_history/data.json, whose data are reflected in the delivered workbook and source tables.',
 'For future window experiments, retain English labels and Times New Roman, export PNG + SVG, and write to a new result directory.',
 'Development is not OOS; do not combine independent accounts without marking the 2020 reset.',
 'The old completion manifests describe historical figure versions. The separate format_and_data_validation.json proves current reporting-only changes while keeping original mathematics, model weights and numerical source files unchanged.',
 '', 'Suggested main-report figures: 01, 02, 05, 06, 10, 12, 18, 22, 23, 25.',
 'Use 14 and 15 only as supplementary legacy risk diagnostics. All other figures are useful analysis or appendix material.']
(ATLAS/'REPRODUCE.txt').write_text('\n'.join(readme)+'\n','utf-8')
index=ATLAS/'index.html';text=index.read_text('utf-8')
if 'English data workbook' not in text:text=text.replace('<nav>','<p><a href="Backtest_Results_EN_TNR.xlsx">English data workbook</a> | <a href="README.txt">Figure catalog</a> | <a href="REPRODUCE.txt">Reproduction notes</a></p><nav>')
index.write_text(text,'utf-8')
print(json.dumps(proof,ensure_ascii=False,indent=2))
