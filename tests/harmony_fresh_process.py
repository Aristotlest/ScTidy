"""Fresh-process dependency denial with an actual synthetic adapter run."""
import importlib.abc
import importlib.metadata
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
blocked = []
class Deny(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'harmonypy' or fullname.startswith('harmonypy.'):
            blocked.append(fullname)
            raise ImportError('harmonypy deliberately blocked')
sys.meta_path.insert(0,Deny())
old = importlib.metadata.version

def version(name):
    if name.lower().replace('_','-') == 'harmonypy':
        blocked.append('metadata.version')
        raise RuntimeError('harmonypy metadata deliberately blocked')
    return old(name)
importlib.metadata.version = version
# Prove both guards are active before exercising the adapter.
try:
    __import__('harmonypy')
except ImportError:
    pass
else:
    raise AssertionError('import guard failed')
try:
    importlib.metadata.version('harmonypy')
except RuntimeError:
    pass
else:
    raise AssertionError('metadata guard failed')
before = len(blocked)
import numpy as np
import pandas as pd
import anndata as ad
from sctidy.integration import harmony as sc_integration
from sctidy.integration.harmony import run_harmony
from sctidy._vendor.harmony import harmony
assert Path(sc_integration.__file__).resolve() == ROOT/'sctidy'/'integration'/'harmony.py'
assert Path(harmony.__file__).resolve() == ROOT/'sctidy'/'_vendor/harmony/harmony.py'
rng = np.random.default_rng(71)
a = ad.AnnData(np.ones((60,3)),obs=pd.DataFrame({'batch':['a','b']*30},index=[f'c{i}' for i in range(60)]))
a.obsm['X_pca'] = rng.normal(size=(60,4)) + 2
state = np.random.get_state()
b = run_harmony(a,batch_column='batch',n_clusters=2,max_iter_harmony=2,max_iter_kmeans=3)
assert b.obsm['X_pca_harmony'].shape == (60,4)
assert np.isfinite(b.obsm['X_pca_harmony']).all()
assert b.uns['sctidy']['integration']['run_harmony']['backend_version'] == '0.0.10'
assert 'X_pca_harmony' not in a.obsm
np.testing.assert_array_equal(state[1],np.random.get_state()[1])
assert not any(k == 'harmonypy' or k.startswith('harmonypy.') for k in sys.modules)
# Other libraries may probe optional dependencies; neither probe may be required to succeed.
print('ACTUAL_RUN_OK', {'blocked_probes_after_guards':len(blocked)-before})
