"""Numba ``np.sum`` isolation: results do not depend on earlier fastmath compilations.

numba 0.61.2 shares the compiled ``np.sum`` / ``ndarray.sum()`` implementation of a
signature across callers whatever their ``fastmath`` flag: once a fastmath function
(for example CellRank's ``_softmax``) has compiled it, later freshly compiled
non-fastmath callers get the reassociated sum. The vendored Milo mixed model and the
ctxcore AUC therefore sum with :func:`sctidy._utils.numba_sum.sequential_sum`. Every check
runs in fresh interpreters with an empty ``NUMBA_CACHE_DIR`` so that the kernels are
compiled in that process, once after a fastmath ``np.sum`` trigger and once clean.
"""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

WORKER = textwrap.dedent('''
    import sys
    sys.path.insert(0, sys.argv[4])
    mode, parts, out = sys.argv[1], sys.argv[2].split(','), sys.argv[3]
    import warnings
    import numpy as np
    import numba

    rng = np.random.default_rng(0)
    vec, mat = rng.standard_normal(10007), rng.standard_normal((101, 103))
    arrays = {'c1': vec, 'c2': mat, 'a2': mat[:, 3:50], 'a2s': mat[2:40:3, 1:9],
              's1': vec[::7], 'f2': np.asfortranarray(mat), 'c3': rng.standard_normal((7, 11, 13)),
              'e1': np.empty(0)}
    if mode == 'trigger':
        fast_np = numba.njit(fastmath=True)(lambda a: np.sum(a))
        fast_method = numba.njit(fastmath=True)(lambda a: a.sum())
        for a in (vec, mat, mat[:, 3:50]):
            fast_np(a)
            fast_method(a)
    saved = {}
    if 'helper' in parts:
        from sctidy._utils.numba_sum import sequential_sum
        reference = numba.njit(lambda a: np.sum(a))
        for name, a in arrays.items():
            saved['helper_' + name] = np.float64(sequential_sum(a))
            saved['npsum_' + name] = np.float64(reference(a))
    if 'milo' in parts:
        import pandas as pd
        import anndata as ad
        from scipy import sparse
        from sctidy.stats.milo import build_milo_nhoods, run_milo_da
        r = np.random.default_rng(2)
        n, k = 240, 8
        x = np.concatenate([r.normal(0, 1, (n // 2, 3)), r.normal(4, 1, (n // 2, 3))])
        d = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))
        np.fill_diagonal(d, np.inf)
        nn = np.argsort(d, axis=1)[:, :k]
        rows = np.repeat(np.arange(n), k)
        dist = sparse.csr_matrix((d[rows, nn.ravel()], (rows, nn.ravel())), shape=(n, n))
        conn = ((dist + dist.T) > 0).astype(float).tocsr()
        sample = np.array([f's{i % 8}' for i in range(n)])
        obs = pd.DataFrame({'sample': sample,
                            'condition': np.where(np.isin(sample, ['s0', 's1', 's2', 's3']), 'A', 'B'),
                            'donor': [f'd{int(s[1]) % 4}' for s in sample]},
                           index=[f'c{i}' for i in range(n)])
        a = ad.AnnData(obs=obs)
        a.obsm['X_pca'] = x
        a.obsp['distances'], a.obsp['connectivities'] = dist, conn
        a.uns['neighbors'] = {'distances_key': 'distances', 'connectivities_key': 'connectivities',
                              'params': {'use_rep': 'X_pca', 'n_neighbors': k}}
        b = build_milo_nhoods(a, neighbors_key='neighbors', prop=0.2, random_seed=1)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            res = run_milo_da(b, sample_column='sample', design='~ condition + (1 | donor)')['results']
        for column in res.columns:
            if column != 'index_cell':
                saved['milo_' + column] = res[column].to_numpy(dtype=float, na_value=np.nan)
    if 'cistarget' in parts:
        import pandas as pd
        from sctidy.regulon._ctxcore_native import aucs
        r = np.random.default_rng(5)
        total_genes, n_genes, n_features = 1000, 300, 40
        ranks = np.stack([r.permutation(total_genes)[:n_genes] for _ in range(n_features)]).astype(np.int32)
        rnk = pd.DataFrame(ranks, index=[f'm{i}' for i in range(n_features)],
                           columns=[f'g{j}' for j in range(n_genes)])
        saved['cistarget_weighted'] = aucs(rnk, total_genes, r.uniform(0.5, 2.0, n_genes), 0.5)
        saved['cistarget_unweighted'] = aucs(rnk, total_genes, np.ones(n_genes), 0.5)
    np.savez(out, **saved)
''')


def _run(tmp_path, mode, parts):
    """Run the worker in a fresh interpreter with an empty numba cache; return its arrays."""
    tag = f'{mode}_{"_".join(parts)}'
    script, out = tmp_path / 'worker.py', tmp_path / f'{tag}.npz'
    script.write_text(WORKER)
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               NUMBA_NUM_THREADS='1', MPLBACKEND='Agg', NUMBA_CACHE_DIR=str(tmp_path / f'numba_cache_{tag}'))
    return subprocess.Popen([sys.executable, '-B', '-I', str(script), mode, ','.join(parts), str(out), str(ROOT)],
                            cwd=tmp_path, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE), out


def _collect(runs):
    results = []
    for process, out in runs:
        stdout, stderr = process.communicate(timeout=900)
        assert process.returncode == 0, stdout + stderr
        with np.load(out) as data:
            results.append({key: data[key] for key in data.files})
    return results


def _assert_bitwise(actual, expected):
    assert set(actual) == set(expected)
    for key in expected:
        a, b = np.asarray(actual[key]), np.asarray(expected[key])
        assert a.dtype == b.dtype and a.shape == b.shape, key
        assert a.tobytes() == b.tobytes(), (key, np.nanmax(np.abs(a - b)) if a.size else None)


def test_helper_equals_clean_numba_sum_bitwise(tmp_path):
    clean, trigger = _collect([_run(tmp_path, 'clean', ['helper']), _run(tmp_path, 'trigger', ['helper'])])
    helper = {k: v for k, v in clean.items() if k.startswith('helper_')}
    assert len(helper) == 8
    for key, value in helper.items():
        # numba's own np.sum compiled in a clean process is the reference.
        assert value.tobytes() == clean['npsum_' + key[len('helper_'):]].tobytes(), key
        # The helper is unaffected by the earlier fastmath np.sum compilation.
        assert value.tobytes() == trigger[key].tobytes(), key
    assert clean['helper_e1'] == 0.0


@pytest.mark.skipif(importlib.util.find_spec('formulaic') is None,
                    reason="optional 'sctidy[de]' (formulaic) not installed")
def test_milo_mixed_model_independent_of_fastmath_sum(tmp_path):
    clean, trigger = _collect([_run(tmp_path, 'clean', ['milo']), _run(tmp_path, 'trigger', ['milo'])])
    assert {'milo_log_fc', 'milo_se', 'milo_donor_variance', 'milo_log_likelihood',
            'milo_dispersion'} <= set(clean)
    assert np.isfinite(clean['milo_log_fc']).sum() > 10
    _assert_bitwise(trigger, clean)


def test_cistarget_auc_independent_of_fastmath_sum(tmp_path):
    clean, trigger = _collect([_run(tmp_path, 'clean', ['cistarget']), _run(tmp_path, 'trigger', ['cistarget'])])
    assert clean['cistarget_weighted'].shape == (40,)
    _assert_bitwise(trigger, clean)
