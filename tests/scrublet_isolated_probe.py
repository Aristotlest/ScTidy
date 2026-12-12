"""Run from /tmp with -I; argument is the unpacked wheel or source root."""
import importlib.abc
import importlib.metadata
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, sys.argv[1])


class DenyExternal(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'scrublet', 'annoy', 'umap', 'fa2', 'community'}:
            raise ImportError('Deliberately absent: ' + fullname)


sys.meta_path.insert(0, DenyExternal())
original_version = importlib.metadata.version


def version(name):
    if name in ('scrublet', 'annoy'):
        raise importlib.metadata.PackageNotFoundError(name)
    return original_version(name)


importlib.metadata.version = version
import anndata as ad
import numpy as np
import pandas as pd
from sctidy.qc.doublets import run_scrublet, remove_doublets
from sctidy._vendor.scrublet import Scrublet
from sctidy._vendor.scrublet._annoy import AnnoyIndex

rng = np.random.default_rng(42)
x = rng.poisson(rng.lognormal(0, 1, (300, 200)))
a = ad.AnnData(x, obs=pd.DataFrame({'capture': ['A'] * 150 + ['B'] * 150},
                                  index=[f'c{i:04}' for i in range(300)]))
a.uns['sctidy'] = {'sources': {'X': {'kind': 'counts'}}}
a.layers['counts'] = a.X.copy()
a.raw = a.copy()
state = np.random.get_state()
b = run_scrublet(a, source='layer:counts', library_column='capture', n_prin_comps=10,
                 threshold={'A': .2, 'B': .3})
assert all(np.array_equal(x, y) for x, y in zip(state, np.random.get_state()))
assert b.obs['scrublet_score'].notna().all()
assert 'scrublet_score' not in a.obs
np.testing.assert_array_equal(a.X, b.X)
np.testing.assert_array_equal(a.raw.X, b.raw.X)
np.testing.assert_array_equal(a.layers['counts'], b.layers['counts'])
for label, threshold in [('A', .2), ('B', .3)]:
    obs = b.obs[b.obs.capture == label]
    np.testing.assert_array_equal(obs['scrublet_class'].eq('doublet'), obs['scrublet_score'] > threshold)
backend = Scrublet(x, random_state=17)
backend.scrub_doublets(n_prin_comps=10, verbose=False)
for threshold in (.2, .3):
    np.testing.assert_array_equal(backend.call_doublets(threshold, verbose=False), backend.doublet_scores_obs_ > threshold)
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / 'synthetic.h5ad'
    b.write_h5ad(path)
    loaded = ad.read_h5ad(path)
    filtered = remove_doublets(loaded)
    assert filtered.n_obs == int((~b.obs['scrublet_class'].eq('doublet')).sum())
    assert len(filtered.uns['sctidy']['scrublet']['cells']) == 300
assert not any(n == 'scrublet' or n.startswith('scrublet.') or n == 'annoy' or n.startswith('annoy.') for n in sys.modules)
print('ISOLATED_CONTRACT_OK', AnnoyIndex.__module__)
