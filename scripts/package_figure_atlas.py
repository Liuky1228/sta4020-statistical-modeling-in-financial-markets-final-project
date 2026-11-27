"""Package the verified figure atlas and append it to the compact project archive."""
from pathlib import Path
import hashlib,json,shutil,zipfile

ROOT=Path(__file__).resolve().parents[1]
ATLAS=ROOT/'output/figure_atlas_20261110'
ARCHIVE=ROOT/'阶段正式归档_20261110'
TARGET=ARCHIVE/'汇报图表_English_TimesNewRoman'
PACKAGE=ROOT/'outputs/Project_Figures_EN_TNR_20261110.zip'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()

proof=json.loads((ATLAS/'format_and_data_validation.json').read_text('utf-8'))
assert proof['figures_verified']==25 and proof['standalone_panels_verified']==49
assert proof['figure_25_primary_and_confirmation_saved_separately']
assert not proof['models_retrained'] and not proof['forecasts_trades_or_weights_changed']
shutil.copy2(__file__,ATLAS/'reproduction/scripts/package_figure_atlas.py')
paths=sorted(p for p in ATLAS.rglob('*') if p.is_file() and p.name!='delivery_manifest.json')
records=[{'path':p.relative_to(ATLAS).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in paths]
manifest={'report_figures':25,'standalone_panels':49,'formats':['PNG 300 dpi','SVG'],
          'font':'Times New Roman','language':'English','files':records}
(ATLAS/'delivery_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),'utf-8')
paths.append(ATLAS/'delivery_manifest.json')
for p in paths:
    dest=TARGET/p.relative_to(ATLAS);dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(p,dest)
    assert sha(p)==sha(dest),str(dest)
PACKAGE.parent.mkdir(exist_ok=True)
with zipfile.ZipFile(PACKAGE,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in paths:z.write(p,'Project_Figures_EN_TNR/'+p.relative_to(ATLAS).as_posix())
with zipfile.ZipFile(PACKAGE) as z:
    assert z.testzip() is None and len(z.namelist())==len(paths)
    for r in records:
        assert hashlib.sha256(z.read('Project_Figures_EN_TNR/'+r['path'])).hexdigest()==r['sha256']
entry='''最新汇报图表入口（2026-11-10）

请打开 汇报图表_English_TimesNewRoman/index.html 浏览当前正式图表。
25张整图均已保留，另有49张独立面板，均为全英文 Times New Roman，提供300dpi PNG和可编辑SVG。
整图：汇报图表_English_TimesNewRoman/figures/
单图：汇报图表_English_TimesNewRoman/single_figures/
第25图单图：single_figures/25_paired_Sharpe_uncertainty/
  25a_primary_test_2020_2025：主要测试期
  25b_confirmation_2026：2026确认期

英文数据表：Backtest_Results_EN_TNR.xlsx；图表释义与来源：figure_catalog.json。
复现代码：reproduction/；小型冻结源数据：source_data/。
格式和数据核验：format_and_data_validation.json；文件哈希：delivery_manifest.json。
已核对81份数值来源、18份选定模型权重、17份数学实现代码，未改变预测、交易或组合权重。

原 项目/ 目录保留历史快照。今后写PDF、PPT请优先采用此次图表补充目录。
后续实验继续采用英文、Times New Roman、整图与独立单图双份输出规范，规则已写入工作区AGENTS.md。
'''
(ARCHIVE/'最新图表入口.txt').write_text(entry,'utf-8')
result={'copied_files':len(paths),'archive_directory':str(TARGET),
        'logical_bytes':sum(p.stat().st_size for p in paths),'package':str(PACKAGE),
        'package_bytes':PACKAGE.stat().st_size,'package_sha256':sha(PACKAGE),'copy_and_zip_hashes_verified':True}
(ARCHIVE/'归档校验/英文图表追加核验.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),'utf-8')
print(json.dumps(result,ensure_ascii=False,indent=2))
