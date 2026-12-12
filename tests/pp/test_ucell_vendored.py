"""Synthetic CPU equivalence and forbidden-import regression tests."""
import os
import sys
from pathlib import Path
import subprocess
import textwrap

import anndata as ad
import numpy as np
import pandas as pd
import importlib.util
import pytest
from scipy import sparse

from sctidy.pp.ucell_scoring import add_ucell_score

from tests._ucell_r_reference import r_ucell_scores

needs_pyucell = pytest.mark.skipif(importlib.util.find_spec('pyucell') is None, reason='optional upstream pyucell (oracle) not installed')


@pytest.mark.parametrize('storage', [np.asarray, sparse.csr_matrix, sparse.csc_matrix])
@pytest.mark.parametrize('ties', ['average', 'min', 'max', 'dense', 'ordinal'])
@pytest.mark.parametrize('missing', ['impute', 'skip'])
@pytest.mark.parametrize('jobs', [1, 2])
@pytest.mark.parametrize('chunk', [1, 3])
def test_default_cpu_oracle(storage, ties, missing, jobs, chunk):
    a = ad.AnnData(storage(np.array([[4., 4., 1., 0.], [0., 2., 2., 3.],
                                    [0., 0., 0., 0.], [2., 1., 4., 4.]])),
                   obs=pd.DataFrame(index=['c1', 'c2', 'c3', 'c4']),
                   var=pd.DataFrame(index=['A', 'B', 'C', 'D']))
    signatures = {'positive': ['A', 'B'], 'mixed': ['A+', 'C-'],
                  'negative': ['B-'], 'missing': ['D', 'absent']}
    kw = dict(signatures=signatures, max_rank=3, ties_method=ties,
              missing_genes=missing, n_jobs=jobs, chunk_size=chunk, w_neg=.7)
    # Four genes with max_rank=3: zero tie blocks rank <= max_rank, where the
    # vendored backend follows R UCell (dense frankv ranks) rather than upstream.
    if jobs > 1:  # only n_jobs=1 is supported in this release
        with pytest.raises(ValueError, match='n_jobs=2: multi-threaded'):
            add_ucell_score(a, **kw)
        return
    expected = r_ucell_scores(a.X, list(a.var_names), signatures, 3, ties, missing, .7)
    with pytest.warns(UserWarning, match='absent'):
        actual = add_ucell_score(a, **kw)
    assert list(actual.obs.columns) == [f'{n}_UCell' for n in signatures]
    for name in signatures:
        assert actual.obs[f'{name}_UCell'].dtype == np.float64
        np.testing.assert_allclose(actual.obs[f'{name}_UCell'], expected[name], rtol=1e-14, atol=1e-15)
    assert not a.obs.columns.size
    assert (actual.obs.negative_UCell == 0).all()


@needs_pyucell
@pytest.mark.parametrize('ties', ['average', 'min', 'max', 'dense', 'ordinal'])
@pytest.mark.parametrize('missing', ['impute', 'skip'])
def test_upstream_parity_when_zero_blocks_rank_above_max_rank(ties, missing):
    import pyucell  # Independent installed upstream oracle only.
    # Every cell has >= 8 distinct nonzero values and max_rank=6, so no zero can
    # rank <= max_rank: the sparse fast path must equal installed upstream pyUCell.
    rng = np.random.default_rng(5)
    x = rng.gamma(2., 1., (6, 20)) * (rng.random((6, 20)) < .6)
    x[:, :8] += 1.
    a = ad.AnnData(sparse.csr_matrix(x), obs=pd.DataFrame(index=[f'c{i}' for i in range(6)]),
                   var=pd.DataFrame(index=[f'G{i}' for i in range(20)]))
    signatures = {'pos': ['G0', 'G3', 'G12'], 'mixed': ['G1+', 'G15-', 'absent']}
    kw = dict(signatures=signatures, max_rank=6, ties_method=ties, missing_genes=missing, w_neg=.5)
    expected = a.copy()
    pyucell.compute_ucell_scores(expected, **kw, n_jobs=1, device='cpu')
    with pytest.warns(UserWarning, match='absent'):
        actual = add_ucell_score(a, **kw)
    reference = r_ucell_scores(x, list(a.var_names), signatures, 6, ties, missing, .5)
    for name in signatures:
        col = f'{name}_UCell'
        np.testing.assert_allclose(actual.obs[col], expected.obs[col], rtol=1e-6, atol=1e-7)  # upstream float32
        np.testing.assert_allclose(actual.obs[col], reference[name], rtol=1e-14, atol=1e-15)


# Also used by the isolated wheel validation script; no oracle imports here.
CPU_SMOKE = '''
import importlib.abc
import sys
class Reject(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'pyucell', 'scanpy', 'torch'}:
            raise AssertionError('Forbidden import: ' + fullname)
sys.meta_path.insert(0, Reject())
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sctidy.pp.ucell_scoring import add_ucell_score, score_ucell_bulk
from sctidy.core.tidy_object import sctidy_object
x = np.array([[4., 4., 0.], [0., 2., 3.], [0., 0., 0.]])
a = ad.AnnData(sparse.csc_matrix(x), obs=pd.DataFrame(index=['c1','c2','c3']),
               var=pd.DataFrame(index=['A','B','C']))
sig = {'s': ['A+', 'C-']}
direct = add_ucell_score(a, signatures=sig, max_rank=3, n_jobs=1, chunk_size=2)
try:
    add_ucell_score(a, signatures=sig, max_rank=3, n_jobs=2, chunk_size=2)
except ValueError as exc:
    assert 'multi-threaded' in str(exc)
else:
    raise AssertionError('n_jobs=2 must be rejected')
stored = add_ucell_score(a, signatures=sig, max_rank=3, store_ranks=True, chunk_size=2)
reused = add_ucell_score(a, signatures=sig, max_rank=3, ranks=stored.uns['ucell_ranks'])
np.testing.assert_array_equal(direct.obs.s_UCell, stored.obs.s_UCell)
np.testing.assert_array_equal(direct.obs.s_UCell, reused.obs.s_UCell)
wrapped = add_ucell_score(sctidy_object(a), signatures=sig, max_rank=3)
np.testing.assert_array_equal(wrapped.adata.obs.s_UCell, direct.obs.s_UCell)
f = pd.DataFrame(x.T, index=a.var_names, columns=a.obs_names)
b = score_ucell_bulk(f, signatures=sig, max_rank=3, store_ranks=True)
r = score_ucell_bulk(f, signatures=sig, max_rank=3, ranks=b['ranks'])
np.testing.assert_array_equal(b['sample_scores'].s_UCell, direct.obs.s_UCell)
pd.testing.assert_frame_equal(b['sample_scores'], r['sample_scores'])
assert not any(n.split('.')[0] in {'pyucell','scanpy','torch'} for n in sys.modules)
print('CPU AnnData/bulk/store/reuse/wrapper smoke passed')
'''


def test_production_cpu_without_external_imports(tmp_path):
    root = Path(__file__).resolve().parents[2]
    script = tmp_path / 'smoke.py'
    script.write_text('import sys\nsys.path.insert(0, ' + repr(str(root)) + ')\n' + textwrap.dedent(CPU_SMOKE))
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MPLBACKEND='Agg')
    result = subprocess.run([sys.executable, '-B', '-I', str(script)],
                            cwd=tmp_path, env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'smoke passed' in result.stdout
