import unittest
import numpy as np
import pandas as pd
import torch
from .common import *

def audit():
    results=[]
    def check(name,condition):
        results.append({'check':name,'passed':bool(condition)})
        if not condition:raise AssertionError(name)
    lock=read(OUT/'locked_selection.json')
    check('locked configuration unchanged',lock['config_sha256']==sha256(CFG_PATH))
    check('selection excludes OOS results',lock['validation_years']==[2018,2019] and not lock['OOS_metrics_used_for_selection'])
    reference={a['prediction_year']:a for a in read(DATA/'splits/annual_manifest.json')['annual']}
    priors=read(OUT/'priors/manifest.json')
    for a in priors['annual']:
        year=a['prediction_year']
        check(f'S1 {year} exact historical training sample hash',a['training']['sorted_row_ids_sha256']==reference[year]['S1']['sorted_row_ids_sha256'])
        check(f'S1 {year} past-only outcomes',pd.Timestamp(a['training']['latest_label_end'])<pd.Timestamp(year,1,1))
    samplecounts={a['year']:a['inference_origins'] for a in read(DATA/'samples/metadata.json')['annual']}
    for year in cfg()['validation_years']+cfg()['OOS_years']:
        p=pd.read_parquet(OUT/f'predictions/predictions_{year}.parquet')
        check(f'{year} all past-only eligible inference origins retained',len(p)==samplecounts[year] and p.row_id.is_unique)
        check(f'{year} prediction timing provenance',p.model_fit_cutoff.lt(p.decision_date).all() and p.latest_training_label_end.le(p.model_fit_cutoff).all())
        check(f'{year} finite arithmetic predictions',np.isfinite(p.predicted_return_21_simple).all())
        encoded=read(OUT/f'encoded/{year}/manifest.json')
        check(f'{year} inference descriptors exclude future windows',encoded['features']==312 and not encoded['future_window_used'])
        for stage,epoch in [('S2',lock['S2_epochs']),('S3',lock['S3_epochs'])]:
            ck=torch.load(OUT/f'models/{year}/{stage}_epoch{epoch}.pt',map_location='cpu',weights_only=False)
            check(f'{year} {stage} exact stage training hash',ck['training']['sorted_row_ids_sha256']==reference[year][stage]['sorted_row_ids_sha256'])
            check(f'{year} {stage} configuration fixed',ck['config_sha256']==lock['config_sha256'])
            check(f'{year} {stage} realized training labels',pd.Timestamp(ck['training']['latest_label_end'])<pd.Timestamp(year,1,1))
            if stage=='S2':
                state=ck['model']
                check(f'{year} four-layer 40-input Transformer',tuple(state['encoder.input.weight'].shape)==(128,40) and 'encoder.blocks.3.qkv.weight' in state and 'encoder.blocks.4.qkv.weight' not in state)
            else:check(f'{year} nonlinear 312-input readout',tuple(ck['model']['net.1.weight'].shape)==(256,312))
    from .test_return import ReturnTests
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(ReturnTests)
    tests=unittest.TextTestRunner(verbosity=1).run(suite)
    check('return model mathematical and gradient tests',tests.wasSuccessful())
    write_json(OUT/'return_quality_checks.json',{'passed':True,'checks':results,'check_count':len(results),'unit_tests':tests.testsRun})
    log(f'Return audit passed: {len(results)} invariants; {tests.testsRun} tests')
