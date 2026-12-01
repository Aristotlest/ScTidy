import json,sys,os,importlib.util
import anndata as ad
import numpy as np
import pandas as pd
from scipy.io import mmread
snapshot=sys.argv[1]; project=sys.argv[2]
sys.path.insert(0,snapshot)
sys.path.insert(1,project)
# Load frozen detector implementation explicitly; imported helpers resolve to snapshot first.
spec=importlib.util.spec_from_file_location('_frozen_sc_doublets',os.path.join(snapshot,'sc_doublets.py'))
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
run_scdblfinder=module.run_scdblfinder
inp,out=sys.argv[3:]; z=json.load(open(inp)); x=mmread(z['matrix']).tocsr()
obs=pd.DataFrame({'capture':[z['capture_id']]*x.shape[0]},index=z['cell_ids'])
a=ad.AnnData(X=x,obs=obs,var=pd.DataFrame(index=z['feature_ids']))
r=run_scdblfinder(a,source='X',library_column='capture',expected_doublet_rate=None,seed=int(z['seed']),n_jobs=1)
d=r.uns['sctidy']['scdblfinder']['cells']
pd.DataFrame({'cell_id':d.index.astype(str),'score':d.score.to_numpy(),'class':d['class'].astype(object).to_numpy()}).to_csv(out,index=False)
# Audit is deliberately separate from predictions, and contains no truth.
def _json_safe(value):
    if isinstance(value, dict):return {str(k):_json_safe(v) for k,v in value.items()}
    if isinstance(value, (list,tuple,np.ndarray)):return [_json_safe(v) for v in value]
    if isinstance(value,np.generic):return _json_safe(value.item())
    if isinstance(value,float) and not np.isfinite(value):return None
    return value
import _scdblfinder as backend
import hashlib
from pathlib import Path
audit={'algorithm_version':backend.VERSION,'implementation_path':backend.__file__,
       'implementation_sha256':hashlib.sha256(Path(backend.__file__).read_bytes()).hexdigest(),
       'config':r.uns['sctidy']['scdblfinder']['config'],
       'libraries':r.uns['sctidy']['scdblfinder']['libraries']}
Path(out).with_name('audit.json').write_text(json.dumps(_json_safe(audit),allow_nan=False,indent=2))
