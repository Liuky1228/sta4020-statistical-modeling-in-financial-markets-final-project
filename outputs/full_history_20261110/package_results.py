"""Validate exported workbook caches and package the requested results."""
import hashlib,json,zipfile
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[2]
DEST=ROOT/'outputs/full_history_20261110'
SOURCE=ROOT/'output/portfolio_v1/full_history'
NS={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

source_manifest=json.loads((SOURCE/'source_manifest.json').read_text('utf-8'))
for record in source_manifest['sources']:
    assert digest(ROOT/record['path'])==record['sha256'],record['path']
assert digest(ROOT/'output/portfolio_v1/locked_selection.json')==source_manifest['locked_selection_sha256']
data=json.loads((SOURCE/'data.json').read_text('utf-8'))
workbook=DEST/'Backtest_Results_EN_TNR.xlsx'
maximum_error=0.;cached_values=0
with zipfile.ZipFile(workbook) as z:
    book=ET.fromstring(z.read('xl/workbook.xml'))
    sheets=book.findall('m:sheets/m:sheet',NS)
    assert [s.attrib['name'] for s in sheets]==['Period Results','Figures','Annual Results','Daily NAV','Daily Returns']
    error_cells=[]
    for name in z.namelist():
        if name.startswith('xl/worksheets/sheet') and name.endswith('.xml'):
            xml=ET.fromstring(z.read(name))
            error_cells.extend((name,c.attrib['r']) for c in xml.findall('.//m:c',NS) if c.attrib.get('t')=='e')
    assert not error_cells,error_cells
    xml=ET.fromstring(z.read('xl/worksheets/sheet4.xml'))
    cells={c.attrib['r']:c for c in xml.findall('.//m:c',NS)}
    for i,record in enumerate(data['daily_NAV']):
        for j,model in enumerate(data['models']):
            address=f'{chr(68+j)}{i+7}';cell=cells[address]
            assert cell.find('m:f',NS) is not None,address
            v=cell.find('m:v',NS);assert v is not None,address
            maximum_error=max(maximum_error,abs(float(v.text)-record[model+'_linked_NAV']))
            cached_values+=1
    assert maximum_error<1e-9
validation={'source_files_unchanged':len(source_manifest['sources']),'selection_unchanged':True,
            'saved_workbook_error_cells':error_cells,'saved_workbook_NAV_cached_values_checked':cached_values,
            'maximum_cached_NAV_difference':maximum_error,'dates':len(data['daily_NAV']),
            'period_metrics':len(data['summary']),'annual_metrics':len(data['annual']),
            'display_link_is_continuous_holdings':False,'2026_account_continuous_from_2025':True}
(DEST/'交付核验.json').write_text(json.dumps(validation,ensure_ascii=False,indent=2),'utf-8')
files=sorted(SOURCE.glob('*.csv'))+sorted(SOURCE.glob('*.png'))+[SOURCE/'数据说明.txt',SOURCE/'source_manifest.json',workbook,DEST/'workbook_validation.json',DEST/'交付核验.json']
manifest={'files':[{'file':p.name,'bytes':p.stat().st_size,'sha256':digest(p)} for p in files]}
(DEST/'交付文件清单.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),'utf-8')
files.append(DEST/'交付文件清单.json')
package=DEST/'完整净值与模型数据.zip'
with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in files:z.write(p,p.name)
with zipfile.ZipFile(package) as z:assert z.testzip() is None and len(z.namelist())==len(files)
print(json.dumps({'validation':validation,'package':str(package),'files':len(files),'bytes':package.stat().st_size},ensure_ascii=False))
