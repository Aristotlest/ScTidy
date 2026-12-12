"""Vendored pyslingshot 0.2.0 + pcurvepy2 0.2.1 (sc_slingshot): oracle equality, contracts (synthetic only).

The installed pyslingshot/pcurvepy2 are test-only oracles, imported inside the
tests and skipped when absent. pyslingshot declares numpy<2 but runs on the
environment's NumPy 2.x; its only NumPy-related difference is a
DeprecationWarning (NumPy>=1.25) when ``construct_mst`` stores a 1 x 1 array in
a scalar slot, which the vendored copy avoids by storing element [0, 0] (same
value). The oracle needs no NumPy shim; its warnings are ignored.

Upstream keeps the curves of a branch in a ``set`` of PrincipalCurve objects,
which iterate in memory-address order. With three or more child curves at a
branch cluster (a multifurcation), the order of the averaged curves, and so the
floating-point rounding of the average, varies between runs, and later epochs
amplify it. The vendored copy uses an insertion-ordered dict (lineage order)
instead, so scTidy is deterministic. Binary trees are compared with the
unmodified oracle; for multifurcating trees the oracle gets a test-only
insertion-ordered set, which reproduces the vendored order exactly.
"""
import base64
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from sctidy.core.history import get_history, methods_text
from sctidy.trajectory.slingshot import run_slingshot
from sctidy.core.tidy_object import sctidy_object

ROOT = Path(__file__).resolve().parents[2]
VENDOR = {'slingshot': ROOT / 'sctidy' / '_vendor' / 'slingshot',
          'pcurvepy2': ROOT / 'sctidy' / '_vendor' / 'pcurvepy2'}
FORBIDDEN = ('pyslingshot', 'pcurvepy2', 'matplotlib', 'seaborn', 'tqdm', 'networkx')
needs_oracle = pytest.mark.skipif(
    importlib.util.find_spec('pyslingshot') is None or importlib.util.find_spec('pcurvepy2') is None,
    reason='optional upstream pyslingshot/pcurvepy2 (oracle) not installed')

# ------------------------------------------------------------------ data

TOPOLOGIES = {
    'linear': np.array([[0, 0], [2, 0.5], [4, 0.5], [6, 0]], float),
    'bifurcating': np.array([[0, 0], [2, 0], [4, 0], [6, 1.5], [8, 3], [6, -1.5], [8, -3]], float),
    'two_branches': np.array([[0, 0], [2, 0], [4, 0], [6, 2], [8, 4], [6, -2], [8, -1.5],
                              [10, -1], [7.5, -4.5]], float),
}


def _adata(topology, n_per=40, n_dims=2, seed=0, dtype=np.float64, unused=False):
    rng = np.random.default_rng(seed)
    centres = TOPOLOGIES[topology]
    if n_dims > 2:
        centres = np.column_stack([centres, rng.normal(scale=0.5, size=(len(centres), n_dims - 2))])
    labels = np.repeat(np.arange(len(centres)), n_per)
    x = centres[labels] + rng.normal(scale=0.4, size=(len(labels), n_dims))
    perm = rng.permutation(len(labels))
    labels, x = labels[perm], x[perm]
    categories = [f'k{i}' for i in range(len(centres))] + (['unused'] if unused else [])
    obs = pd.DataFrame({'cluster': pd.Categorical([f'k{i}' for i in labels], categories=categories),
                        'score': rng.normal(size=len(labels))},
                       index=[f'c{i}' for i in range(len(labels))])
    a = ad.AnnData(obs=obs)
    a.obsm['X_umap'] = x.astype(dtype)
    return a


class _OrderedSet(dict):
    """Test-only stand-in for ``set()`` in avg_curves: insertion (lineage) order."""

    def add(self, value):
        self[value] = None


def _order_branch_curves(monkeypatch):
    """Give the oracle the vendored (insertion, lineage) branch-curve order."""
    import importlib
    monkeypatch.setattr(importlib.import_module('pyslingshot.slingshot'), 'set', _OrderedSet,
                        raising=False)


def _max_children(record):
    parents = [p for p, _ in record['mst_edges']]
    return max(parents.count(p) for p in set(parents))


def _quiet():
    context = warnings.catch_warnings()
    context.__enter__()
    warnings.simplefilter('ignore')
    return context


def _upstream(a, out, key='slingshot', direct_anndata=False):
    """Fit the installed pyslingshot on the adapter's inputs and cluster numbering."""
    from pyslingshot import Slingshot
    record = out.uns[key]
    order = list(record['cluster_order'])
    x = np.array(a.obsm[record['use_rep']], dtype=np.float64)
    approx = None if 'approx_points_arg' not in record else record['approx_points_arg']
    context = _quiet()
    try:
        if direct_anndata:
            b = ad.AnnData(obs=a.obs[[record['groupby']]].copy())
            b.obsm['X_umap'] = x
            sling = Slingshot(b, celltype_key=record['groupby'], obsm_key='X_umap',
                              start_node=order.index(record['start_cluster']), approx_points=approx)
        else:
            codes = np.array([order.index(v) for v in a.obs[record['groupby']].astype(str)])
            onehot = np.zeros((a.n_obs, len(order)))
            onehot[np.arange(a.n_obs), codes] = 1.0
            sling = Slingshot(x, onehot, start_node=order.index(record['start_cluster']),
                              end_nodes=[order.index(c) for c in record['end_clusters']],
                              approx_points=approx)
        sling.fit(num_epochs=int(record['n_epochs']))
    finally:
        context.__exit__(None, None, None)
    return sling, order


def _assert_matches_upstream(a, out, sling, order, key='slingshot'):
    record = out.uns[key]
    names = list(record['lineage_names'])
    assert names == [f'lineage_{i + 1}' for i in range(len(sling.lineages))]
    assert {n: list(v) for n, v in record['lineages'].items()} == \
        {n: [order[int(k)] for k in lin] for n, lin in zip(names, sling.lineages)}
    assert list(record['branch_clusters']) == [order[int(k)] for k in sling.branch_clusters]
    assert [list(e) for e in record['mst_edges']] == \
        [[order[p], order[int(c)]] for p in range(len(order)) for c in sling.tree[p]]
    diffs = []
    pseudotime = out.obsm[f'{key}_pseudotime']
    weights = out.obsm[f'{key}_weights']
    assert pseudotime.shape == weights.shape == (a.n_obs, len(names))
    diffs.append(np.abs(weights - sling.cell_weights).max())
    for i, (name, curve) in enumerate(zip(names, sling.curves)):
        diffs.append(np.abs(pseudotime[:, i] - curve.pseudotimes_interp).max())
        diffs.append(np.abs(record['curves'][name] - curve.points_interp[curve.order]).max())
        np.testing.assert_array_equal(record['curve_order'][name], curve.order)
    diffs.append(np.abs(out.obs[f'{key}_unified_pseudotime'].to_numpy() - sling.unified_pseudotime).max())
    # Identical code on identical float64 inputs: exact equality is expected.
    assert max(diffs) == 0.0, diffs
    return max(diffs)


CASES = [  # (topology, kwargs, data, multifurcating)
    ('linear', {}, {}, False),
    ('linear', {'start_cluster': 'k3', 'n_epochs': 5}, {}, False),
    ('bifurcating', {'start_cluster': 'k0'}, {}, False),
    ('bifurcating', {'start_cluster': 'k0', 'end_clusters': ['k4', 'k6']}, {}, False),
    ('two_branches', {'start_cluster': 'k0', 'end_clusters': 'k4', 'approx_points': 0}, {}, False),
    ('two_branches', {'start_cluster': 'k1', 'end_clusters': ['k8', 'k3'], 'n_epochs': 3,
                      'approx_points': 20}, {'n_dims': 3, 'dtype': np.float32, 'unused': True}, True),
    ('bifurcating', {'start_cluster': 'k6', 'approx_points': 60}, {'n_per': 25, 'seed': 4}, False),
]


@needs_oracle
@pytest.mark.parametrize('topology,kwargs,data,multifurcating', CASES)
def test_matches_installed_pyslingshot(topology, kwargs, data, multifurcating, monkeypatch):
    if multifurcating:
        _order_branch_curves(monkeypatch)
    a = _adata(topology, **data)
    out = run_slingshot(a, groupby='cluster', reduction='umap', **kwargs)
    record = out.uns['slingshot']
    assert (_max_children(record) >= 3) is multifurcating
    record_args = dict(record)
    if kwargs.get('approx_points') is not None:
        record_args['approx_points_arg'] = kwargs['approx_points']
    probe = ad.AnnData(obs=out.obs)
    probe.uns['slingshot'] = record_args
    for k in ('slingshot_pseudotime', 'slingshot_weights'):
        probe.obsm[k] = out.obsm[k]
    sling, order = _upstream(a, probe)
    _assert_matches_upstream(a, probe, sling, order)
    ends = kwargs.get('end_clusters') or []
    ends = [ends] if isinstance(ends, str) else ends
    used = [c for c in a.obs['cluster'].cat.categories if c != 'unused']
    assert list(record['cluster_order']) == [c for c in used if c not in ends] + \
        [c for c in used if c in ends]
    assert record['start_cluster'] == kwargs.get('start_cluster', 'k0')
    expected_approx = kwargs.get('approx_points', 150 if a.n_obs > 150 else 0)
    assert record['approx_points'] == expected_approx
    # Every lineage starts at the start cluster and ends in an end cluster when forced.
    for lineage in record['lineages'].values():
        assert lineage[0] == record['start_cluster']
    leaves = {lin[-1] for lin in record['lineages'].values()}
    assert set(ends) <= leaves


def test_multifurcation_is_deterministic():
    """Branch curves are averaged in lineage order, so repeated multifurcating fits are identical."""
    a = _adata('two_branches', n_dims=3, dtype=np.float32, unused=True)
    kwargs = dict(groupby='cluster', reduction='umap', start_cluster='k1', end_clusters=['k8', 'k3'],
                  n_epochs=3)
    first = run_slingshot(a, **kwargs)
    assert _max_children(first.uns['slingshot']) == 3
    for _ in range(4):
        again = run_slingshot(a, **kwargs)
        for key in ('slingshot_pseudotime', 'slingshot_weights'):
            np.testing.assert_array_equal(again.obsm[key], first.obsm[key])
        np.testing.assert_array_equal(again.obs['slingshot_unified_pseudotime'],
                                      first.obs['slingshot_unified_pseudotime'])


@needs_oracle
def test_upstream_anndata_entry_gives_the_same_fit():
    # Upstream's own AnnData path numbers string labels in sorted order (np.unique),
    # which equals the category order here; no end clusters.
    a = _adata('bifurcating')
    out = run_slingshot(a, groupby='cluster', reduction='umap')
    sling, order = _upstream(a, out, direct_anndata=True)
    assert order == sorted(order)
    _assert_matches_upstream(a, out, sling, order)


@needs_oracle
@pytest.mark.parametrize('approx_points,stretch', [(None, 0.0), (0, 0.0), (25, 0.5), (300, 2.0)])
def test_principal_curve_matches_installed_pcurvepy2(approx_points, stretch):
    from pcurvepy2 import PrincipalCurve as Upstream
    from sctidy._vendor.pcurvepy2 import PrincipalCurve as Vendored
    rng = np.random.default_rng(7)
    t = np.sort(rng.uniform(0, 3, 220))
    data = np.column_stack([t, np.sin(t), 0.3 * t ** 2]) + rng.normal(scale=0.1, size=(220, 3))
    weights = rng.uniform(0, 1, 220)
    results = []
    for cls in (Vendored, Upstream):
        curve = cls(k=3)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            curve.fit(data, weights=weights, max_iter=5, approx_points=approx_points)
        d_sq, total = curve.project_to_curve(data, points=curve.points, stretch=stretch)
        results.append((curve.points, curve.pseudotimes, curve.points_interp, curve.pseudotimes_interp,
                        curve.order, d_sq, total))
    for left, right in zip(*results):
        np.testing.assert_array_equal(left, right)


def test_end_clusters_attach_to_their_nearest_non_end_cluster():
    """Upstream indexing quirk: documented, kept in the vendored code, avoided by the adapter."""
    from sctidy._vendor.slingshot import Slingshot
    from sctidy._vendor.slingshot.util import mahalanobis
    a = _adata('bifurcating')
    out = run_slingshot(a, groupby='cluster', reduction='umap', start_cluster='k0',
                        end_clusters=['k4', 'k6'])
    edges = {tuple(e) for e in out.uns['slingshot']['mst_edges']}
    x = np.asarray(a.obsm['X_umap'], dtype=float)
    labels = a.obs['cluster'].astype(str).to_numpy()
    centres = {c: x[labels == c].mean(axis=0) for c in np.unique(labels)}
    covs = {c: np.cov(x[labels == c].T) for c in centres}
    non_end = [c for c in sorted(centres) if c not in ('k4', 'k6')]
    for end in ('k4', 'k6'):
        nearest = min(non_end, key=lambda c: mahalanobis(centres[end], centres[c], covs[end], covs[c])[0, 0])
        assert (nearest, end) in edges, (end, nearest, edges)
    assert {('k3', 'k4'), ('k5', 'k6')} <= edges
    # Upstream numbering (end clusters in the middle) attaches k6 to the cluster with the
    # index of its nearest cluster in the end-removed list, i.e. to the end cluster k4.
    codes = np.array([int(v[1:]) for v in labels])
    sling = Slingshot(x, np.eye(7)[codes], start_node=0, end_nodes=[4, 6])
    with np.errstate(divide='ignore', invalid='ignore'):
        sling.get_lineages()
    assert [[int(k) for k in lin] for lin in sling.lineages] == [[0, 1, 2, 3, 4, 6], [0, 1, 2, 5]]


def test_vendored_fit_has_no_plots_or_pickle_io():
    from sctidy._vendor.slingshot import Slingshot
    a = _adata('linear', n_per=20)
    sling = Slingshot(np.asarray(a.obsm['X_umap'], float),
                      np.eye(4)[a.obs['cluster'].cat.codes.to_numpy()])
    assert sling.plotter is None
    assert not hasattr(sling, 'load_params') and not hasattr(sling, 'save_params')
    with pytest.raises(NotImplementedError, match='debug plots'):
        sling.fit(num_epochs=1, debug_axes=np.empty((2, 2), dtype=object))
    with pytest.raises(ValueError, match='2x2'):
        sling.fit(num_epochs=1, debug_axes=np.empty((1, 2), dtype=object))


# ------------------------------------------------------------- provenance

def test_runtime_closure_imports_no_upstream(tmp_path):
    script = tmp_path / 'smoke.py'
    script.write_text('import sys\nsys.path.insert(0, ' + repr(str(ROOT)) + ')\n' + textwrap.dedent(f'''
        import importlib.abc
        FORBIDDEN = {set(FORBIDDEN)!r}
        class Reject(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in FORBIDDEN:
                    raise AssertionError('Forbidden import: ' + fullname)
        sys.meta_path.insert(0, Reject())
        import warnings
        warnings.simplefilter('error')
        import numpy as np, pandas as pd, anndata as ad
        from sctidy.trajectory.slingshot import run_slingshot
        rng = np.random.default_rng(3)
        centres = np.array([[0, 0], [2, 0], [4, 0], [6, 1.5], [6, -1.5]])
        lab = np.repeat(np.arange(5), 30)
        a = ad.AnnData(obs=pd.DataFrame({{'cl': pd.Categorical([f'k{{i}}' for i in lab])}},
                                        index=[f'c{{i}}' for i in range(len(lab))]))
        a.obsm['X_umap'] = centres[lab] + rng.normal(scale=0.4, size=(len(lab), 2))
        out = run_slingshot(a, groupby='cl', reduction='umap', start_cluster='k0', n_epochs=2)
        assert out.obsm['slingshot_pseudotime'].shape == (150, 2)
        loaded = {{name.split('.')[0] for name in sys.modules}}
        assert not loaded & FORBIDDEN, loaded & FORBIDDEN
        print('vendored slingshot smoke passed')
    '''))
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MPLBACKEND='Agg')
    result = subprocess.run([sys.executable, '-B', '-I', str(script)], cwd=tmp_path, env=env,
                            text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == 'vendored slingshot smoke passed'


@pytest.mark.parametrize('name,version,identical', [
    ('slingshot', '0.2.0', {'lineage.py': 'pyslingshot/lineage.py', 'util.py': 'pyslingshot/util.py',
                            'UPSTREAM-METADATA': 'pyslingshot-0.2.0.dist-info/METADATA'}),
    ('pcurvepy2', '0.2.1', {'pcurve.py': 'pcurvepy2/pcurve.py',
                            'LICENSE': 'pcurvepy2-0.2.1.dist-info/licenses/LICENSE',
                            'UPSTREAM-METADATA': 'pcurvepy2-0.2.1.dist-info/METADATA'}),
])
def test_vendor_manifest_hashes(name, version, identical):
    vendor = VENDOR[name]
    manifest = json.loads((vendor / 'SOURCE_MANIFEST.json').read_text())
    assert manifest['version'] == version
    sha = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
           for p in vendor.iterdir() if p.is_file() and p.name != 'SOURCE_MANIFEST.json'}
    assert sha == manifest['vendored_sha256']
    assert sha['LICENSE'] == manifest['license_sha256']
    assert set(manifest['changes']) == set(sha) - {'NOTICE'} | {'omitted'}
    for ours, theirs in identical.items():
        assert sha[ours] == manifest['source_sha256'][theirs], ours
    assert not list(vendor.glob('plotter.py'))
    module = importlib.import_module(f'sctidy._vendor.{name}')
    assert module.__version__ == version


@needs_oracle
@pytest.mark.parametrize('name,dist', [('slingshot', 'pyslingshot'), ('pcurvepy2', 'pcurvepy2')])
def test_sources_match_installed_distribution_record(name, dist):
    manifest = json.loads((VENDOR[name] / 'SOURCE_MANIFEST.json').read_text())
    distribution = importlib.metadata.distribution(dist)
    assert distribution.version == manifest['version']
    site = Path(distribution.locate_file(''))
    record = {}
    for f in distribution.files:
        if f.hash is not None and f.hash.mode == 'sha256':
            record[str(f)] = base64.urlsafe_b64decode(f.hash.value + '=' * (-len(f.hash.value) % 4)).hex()
    for relative, digest in manifest['source_sha256'].items():
        assert record[relative] == digest, relative
        assert hashlib.sha256((site / relative).read_bytes()).hexdigest() == digest, relative
    for ours, theirs in manifest['vendored_from'].items():
        if manifest['changes'][ours].startswith('Byte-identical'):
            assert (VENDOR[name] / ours).read_bytes() == (site / theirs).read_bytes(), ours


# -------------------------------------------------------------- contracts

def _same(a, b):
    assert a.shape == b.shape
    pd.testing.assert_frame_equal(a.obs, b.obs)
    assert set(a.obsm) == set(b.obsm) and set(a.uns) == set(b.uns)
    for key in a.obsm:
        np.testing.assert_array_equal(a.obsm[key], b.obsm[key])


def test_input_not_mutated_wrapper_inplace_and_overwrite():
    a = _adata('bifurcating', n_per=25)
    before = a.copy()
    out = run_slingshot(a, groupby='cluster', reduction='umap', start_cluster='k0', n_epochs=2)
    assert isinstance(out, ad.AnnData) and out is not a
    _same(a, before)
    record = out.uns['slingshot']
    assert record['sctidy_kind'] == 'slingshot' and record['use_rep'] == 'X_umap'
    assert record['reduction'] == 'umap' and record['groupby'] == 'cluster'
    assert record['storage'] == {'pseudotime': 'slingshot_pseudotime', 'weights': 'slingshot_weights',
                                 'unified_pseudotime': 'slingshot_unified_pseudotime', 'uns': 'slingshot'}
    weights = out.obsm['slingshot_weights']
    assert weights.dtype == np.float64 and ((weights >= 0) & (weights <= 1)).all()
    assert out.obs['slingshot_unified_pseudotime'].dtype == np.float64
    out.obs.loc[out.obs_names[0], 'cluster'] = 'k1'
    assert a.obs['cluster'].iloc[0] == before.obs['cluster'].iloc[0]
    with pytest.raises(ValueError, match='overwrite=True'):
        run_slingshot(out, groupby='cluster', reduction='umap')
    again = run_slingshot(out, groupby='cluster', reduction='umap', start_cluster='k4', n_epochs=2,
                          overwrite=True)
    assert again.uns['slingshot']['start_cluster'] == 'k4'
    other = run_slingshot(out, groupby='cluster', reduction='umap', key_added='sling_b', n_epochs=2)
    assert {'slingshot_pseudotime', 'sling_b_pseudotime'} <= set(other.obsm)
    same = run_slingshot(a, groupby='cluster', reduction='umap', start_cluster='k0', n_epochs=2,
                         inplace=True)
    assert same is a
    np.testing.assert_array_equal(a.obsm['slingshot_pseudotime'], out.obsm['slingshot_pseudotime'])
    obj = sctidy_object(before.copy())
    snapshot = obj.adata.copy()
    wrapped = run_slingshot(obj, groupby='cluster', reduction='umap', start_cluster='k0', n_epochs=2)
    assert isinstance(wrapped, sctidy_object) and wrapped is not obj
    _same(obj.adata, snapshot)
    np.testing.assert_array_equal(wrapped.adata.obsm['slingshot_weights'], out.obsm['slingshot_weights'])
    kept = run_slingshot(obj, groupby='cluster', reduction='umap', start_cluster='k0', n_epochs=2,
                         inplace=True)
    assert kept is obj and 'slingshot_pseudotime' in obj.adata.obsm


def test_validation_errors_do_not_mutate():
    a = _adata('bifurcating', n_per=20)
    a.obs['numeric'] = np.arange(a.n_obs) % 3
    a.obsm['X_line'] = np.asarray(a.obsm['X_umap'])[:, :1].copy()
    before = a.copy()
    ok = dict(groupby='cluster', reduction='umap')
    bad = [
        (dict(ok, groupby='missing'), ValueError, 'groupby'),
        (dict(ok, groupby='numeric'), ValueError, 'strings'),
        (dict(ok, groupby='score'), ValueError, 'strings'),
        (dict(ok, reduction='X_umap'), ValueError, 'storage key'),
        (dict(ok, reduction='pca'), KeyError, 'unknown reduction'),
        (dict(ok, reduction='line'), ValueError, 'at least two columns'),
        (dict(ok, n_epochs=0), ValueError, 'n_epochs'),
        (dict(ok, n_epochs=True), ValueError, 'n_epochs'),
        (dict(ok, n_epochs=2.0), ValueError, 'n_epochs'),
        (dict(ok, approx_points=1), ValueError, 'approx_points'),
        (dict(ok, approx_points=-5), ValueError, 'approx_points'),
        (dict(ok, approx_points=True), ValueError, 'approx_points'),
        (dict(ok, start_cluster='k9'), ValueError, 'start_cluster'),
        (dict(ok, start_cluster=0), TypeError, 'start_cluster'),
        (dict(ok, end_clusters=['k4', 'k4']), ValueError, 'duplicate'),
        (dict(ok, end_clusters=['k9']), ValueError, 'end_clusters'),
        (dict(ok, end_clusters=[4]), TypeError, 'end_clusters'),
        (dict(ok, start_cluster='k4', end_clusters='k4'), ValueError, 'cannot be an end cluster'),
        (dict(ok, end_clusters=['k0']), ValueError, 'pass start_cluster'),
        (dict(ok, key_added='Sling'), ValueError, 'snake_case'),
        (dict(ok, key_added='cluster'), ValueError, 'differ from groupby'),
        (dict(ok, overwrite=1), TypeError, 'overwrite'),
        (dict(ok, inplace='yes'), TypeError, 'inplace'),
    ]
    for kwargs, error, message in bad:
        with pytest.raises(error, match=message):
            run_slingshot(a, **kwargs)
    with pytest.raises(TypeError, match='AnnData or sctidy_object'):
        run_slingshot(np.zeros((3, 3)), **ok)
    _same(a, before)

    missing = a.copy()
    missing.obs['cluster'] = missing.obs['cluster'].astype(object)
    missing.obs.loc[missing.obs_names[0], 'cluster'] = np.nan
    with pytest.raises(ValueError, match='missing values'):
        run_slingshot(missing, **ok)
    one = a.copy()
    one.obs['cluster'] = pd.Categorical(['k0'] * one.n_obs, categories=['k0', 'k1'])
    with pytest.raises(ValueError, match='at least two clusters'):
        run_slingshot(one, **ok)
    small = a.copy()
    small.obs['cluster'] = small.obs['cluster'].cat.add_categories('tiny')
    small.obs.loc[small.obs_names[:2], 'cluster'] = 'tiny'
    with pytest.raises(ValueError, match="cluster 'tiny' has 2 cells"):
        run_slingshot(small, **ok)
    flat = a.copy()
    x = np.asarray(flat.obsm['X_umap']).copy()
    x[(flat.obs['cluster'] == 'k2').to_numpy(), 1] = 1.0
    flat.obsm['X_umap'] = x
    with pytest.raises(ValueError, match="cluster 'k2' has a singular covariance"):
        run_slingshot(flat, **ok)
    infinite = a.copy()
    x = np.asarray(infinite.obsm['X_umap']).copy()
    x[0, 0] = np.inf
    infinite.obsm['X_umap'] = x
    with pytest.raises(ValueError, match='finite'):
        run_slingshot(infinite, **ok)


def test_h5ad_round_trip_history_and_methods_text(tmp_path):
    a = _adata('bifurcating', n_per=25)
    out = run_slingshot(a, groupby='cluster', reduction='umap', start_cluster='k0',
                        end_clusters=['k4', 'k6'], n_epochs=3)
    path = tmp_path / 'slingshot.h5ad'
    out.write_h5ad(path)
    back = ad.read_h5ad(path)
    for key in ('slingshot_pseudotime', 'slingshot_weights'):
        np.testing.assert_array_equal(back.obsm[key], out.obsm[key])
    np.testing.assert_array_equal(back.obs['slingshot_unified_pseudotime'],
                                  out.obs['slingshot_unified_pseudotime'])
    left, right = back.uns['slingshot'], out.uns['slingshot']
    assert set(left) == set(right)
    for key, value in right.items():
        if isinstance(value, dict):
            assert set(left[key]) == set(value)
            for name, item in value.items():
                np.testing.assert_array_equal(np.asarray(left[key][name]), np.asarray(item))
        elif isinstance(value, list):
            assert np.asarray(left[key]).tolist() == value, key
        else:
            assert left[key] == value, key
    # A refit from the file equals the in-memory fit.
    from_file = run_slingshot(back, groupby='cluster', reduction='umap', start_cluster='k0',
                              end_clusters=['k4', 'k6'], n_epochs=3, key_added='refit')
    np.testing.assert_array_equal(from_file.obsm['refit_pseudotime'], out.obsm['slingshot_pseudotime'])
    history = get_history(back)
    assert list(history['function']) == ['run_slingshot']
    assert history['params'].iloc[0]['end_clusters'] == ['k4', 'k6']
    text = methods_text(back)
    body, references = text.split('\nReferences\n')
    assert 'Slingshot (vendored pyslingshot 0.2.0' in body
    for shown in ("groupby='cluster'", "reduction='umap'", "start_cluster='k0'", 'n_epochs=3'):
        assert shown in body
    assert 'approx_points' not in body and 'key_added' not in body
    assert 'doi:10.1186/s12864-018-4772-0' in references
