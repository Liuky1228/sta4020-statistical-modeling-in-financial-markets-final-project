"""Execute the complete chronological three-stage return model, without portfolio claims."""
import os
os.environ.setdefault('OMP_NUM_THREADS','4');os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import argparse
from return_model.common import *

def write_completion_manifest():
    inventory=[]
    mutable={'completion_manifest.json','workflow_status.json','workflow.log','progress.json'}
    for file in OUT.rglob('*'):
        if file.is_file() and file.name not in mutable:
            inventory.append({'path':str(file.relative_to(OUT)),'bytes':file.stat().st_size,'sha256':sha256(file)})
    write_json(OUT/'completion_manifest.json',{'complete':True,'forecasting_only':True,'config_sha256':sha256(CFG_PATH),
      'files':inventory,'mutable_runtime_journals_excluded_from_checksums':sorted(mutable-{'completion_manifest.json'}),
      'source_preprocessing_quality_sha256':sha256(DATA/'quality_checks.json'),
      'code_sha256':{str(file.relative_to(ROOT)):sha256(file) for file in list((ROOT/'scripts/return_model').glob('*.py'))+[ROOT/'scripts/run_return.py']}})

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['all','S1','deep','baselines','evaluate'],default='all');args=p.parse_args()
    if args.stage in ('all','S1'):
        from return_model.s1 import build_s1
        if not (OUT/'priors/manifest.json').exists():build_s1()
        elif read(OUT/'priors/manifest.json')['config_sha256']!=sha256(CFG_PATH):raise ValueError('Prior config mismatch')
    if args.stage in ('all','baselines'):
        from return_model.evaluate import baselines
        baselines()
    if args.stage in ('all','deep'):
        from return_model.train import run_deep
        run_deep()
    if args.stage in ('all','evaluate'):
        from return_model.audit import audit
        audit()
        from return_model.evaluate import evaluate
        evaluate()
    if args.stage in ('all','evaluate'):
        write_completion_manifest()
if __name__=='__main__':main()
