"""Read-only preservation audit, separate from every risk estimator."""
from .common import *

def verify_preservation():
    base=ROOT/'output/return_v1';manifest=base/'completion_manifest.json';files=read(manifest)['files'];bad=[]
    for item in files:
        path=base/item['path']
        if not path.exists() or path.stat().st_size!=item['bytes'] or sha256(path)!=item['sha256']:bad.append(item['path'])
    result={'files_checked':len(files),'bytes':sum(item['bytes'] for item in files),'modified_or_missing':bad,
      'all_unchanged':not bad,'original_manifest_sha256':sha256(manifest)}
    write_json(OUT/'return_preservation_audit.json',result)
    if bad:raise AssertionError('Accepted return artifacts differ from original completion manifest')
    return result
