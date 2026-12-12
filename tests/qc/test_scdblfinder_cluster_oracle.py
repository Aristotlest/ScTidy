"""Native R scDblFinder sampling capture (scDblFinder 1.28.0 cluster sampling and createDoublets); fixture-only, never starts R."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sctidy.qc._scdblfinder_cluster import metacells, draw_pairs, create_pairs, simulate, trim_pools

FIXTURE = Path(__file__).resolve().parents[2] / 'tests/fixtures/scdblfinder/cluster-oracle/fixture'


def load():
    oracle = json.loads((FIXTURE / 'cluster_provenance.json').read_text())
    counts = pd.read_csv(FIXTURE / 'counts.csv', index_col=0).T
    labels = pd.read_csv(FIXTURE / 'clusters.csv').set_index('cell_id')['cluster']
    return oracle, counts, labels


@pytest.mark.parametrize('call', [0, 1])
def test_native_membership_and_mu_replay(call):
    oracle, counts, labels = load()
    rec = oracle['metacells'][call]
    ids = rec['local_ids']
    x = sparse.csr_matrix(counts.loc[ids].to_numpy())
    cl = np.asarray(rec['local_clusters'])
    pools = {c: np.flatnonzero(cl == c) for c in np.unique(cl)}
    members = [[i-1 for i in m['member_local_idx']] for m in rec['members']]
    rng = np.random.default_rng(19)
    state = rng.bit_generator.state
    mu, actual_labels, actual = metacells(
        x, pools, rng, number=rec['n.meta.cells'], cap=rec['meta.cell.size'],
        fixed_members=members)
    assert rng.bit_generator.state == state
    assert actual == members
    assert Counter(actual_labels) == {c: rec['n.meta.cells'] for c in pools}
    for w, m in zip(actual, rec['members']):
        assert {ids[i] for i in w} == set(m['member_ids'])
        assert len(w) == len(set(w)) == min(int(np.ceil(.6*len(pools[m['cluster']]))), rec['meta.cell.size'])
        assert set(labels.loc[[ids[i] for i in w]]) == {m['cluster']}
    np.testing.assert_allclose(mu.toarray(), np.asarray(rec['mu']).T, rtol=0, atol=1e-14)
    assert rec['max_abs_diff'] == 0


def test_pair_structure_and_simulation_distribution():
    oracle, counts, labels = load()
    x = sparse.csr_matrix(counts.to_numpy())
    cl = labels.loc[counts.index].to_numpy()
    retained = np.sort(np.concatenate(list(trim_pools(x, cl).values())))
    # This fixture has identical trimming; fail visibly if that changes.
    assert counts.index[retained].tolist() == oracle['metacells'][0]['local_ids']
    for rec in oracle['cellpair_calls']:
        pc = np.asarray(rec['clusters'])
        pairs = np.array([rec['cell1'], rec['cell2']]).T-1
        assert np.all(pc[pairs[:, 0]] != pc[pairs[:, 1]])
        assert len(set(map(tuple, pairs))) == rec['n_pairs']
        pools = {c: np.flatnonzero(pc == c) for c in np.unique(pc)}
        generated, origins, _ = draw_pairs(pools, rec['requested'], np.random.default_rng(42))
        native_distribution = Counter(tuple(pc[p]) for p in pairs)
        python_distribution = Counter(tuple(pc[p]) for p in generated)
        assert python_distribution.keys() == native_distribution.keys()
        # Pair deduplication depends on RNG; compare bounded distribution only.
        for origin, count in native_distribution.items():
            assert abs(python_distribution[origin]-count) <= max(3, .05*count)
        source = (sparse.csr_matrix(counts.loc[oracle['metacells'][0]['local_ids']].to_numpy())
                  if len(pc) > 6 else sparse.csr_matrix(np.asarray(oracle['metacells'][0]['mu']).T))
        block, _ = create_pairs(source, pairs, pc, np.random.default_rng(0),
                                adjust=0, half=0, resamp=0)
        kind = 'ordinary' if len(pc) > 6 else 'metacell'
        assert block.shape[0] == oracle['gad']['counts_by_kind'][kind]
    fixed = {}
    for key, rec in zip(('metacell', 'triplet'), oracle['metacells']):
        fixed[key] = [[counts.index.get_loc(cell) for cell in m['member_ids']] for m in rec['members']]
        fixed[key] = [[int(np.flatnonzero(retained == i)[0]) for i in w] for w in fixed[key]]
    _, result = simulate(x, sum(r['requested'] for r in oracle['cellpair_calls']), np.random.default_rng(42), cl, fixed_members=fixed)
    actual_counts = Counter(result['kind'])
    native_counts = oracle['gad']['counts_by_kind']
    assert actual_counts['metacell'] == native_counts['metacell']
    assert actual_counts['triplet'] == native_counts['triplet']
    assert abs(actual_counts['ordinary']-native_counts['ordinary']) <= .05*native_counts['ordinary']
    for key, name in [('metacell', 'metacell_members'), ('triplet', 'triplet_members')]:
        assert result['details'][name] == [retained[w].tolist() for w in fixed[key]]
    triples = oracle['triplet_ancestry']['triplets']
    parents = [p for p, kind in zip(result['parents'], result['kind']) if kind == 'triplet']
    for t, p in zip(triples, parents):
        i, j, k = t['metacell_triplet']
        assert i < j < k
        assert [[counts.index[v] for v in w] for w in p] == t['ancestry_ids']
    assert len(parents) == len(triples) == oracle['triplet_ancestry']['n_triplets']


@pytest.mark.parametrize('bad', [[[0, 0]], [[0]], [[0, 2]], [[0., 1.]], []])
def test_replay_rejects_invalid_members(bad):
    with pytest.raises(ValueError, match='fixed_members'):
        metacells(sparse.csr_matrix(np.ones((3, 2))), {'A': np.array([0, 1])},
                  np.random.default_rng(0), number=1, fixed_members=bad)


CREATE = FIXTURE / 'create_doublets.json'


@pytest.mark.skipif(not CREATE.exists(), reason='createDoublets 1.28.0 replay fixture not generated')
def test_create_pairs_replays_r_create_doublets():
    # scDblFinder 1.28.0 createDoublets, cluster mode, adjustSize = halfSize = resamp = 0.25.
    # R's adjusted and halved subsets and Poisson draws are injected; size-adjusted pairs
    # stay at their own position (the 1.28.0 refactor), so every entry must match.
    rec = json.loads(CREATE.read_text())
    assert rec['scDblFinder_version'] == '1.28.0'
    x = sparse.csr_matrix(np.asarray(rec['counts'], float).T)          # cells x genes
    clusters = np.asarray(rec['clusters'])
    pairs = np.asarray(rec['pairs'], int) - 1
    adjusted = np.asarray(rec['adjusted'], int) - 1
    half = np.asarray(rec['half'], int) - 1
    result = np.asarray(rec['result'], float).T                        # pairs x genes
    lam = np.asarray(rec['lambda'], float).T
    assert len(np.intersect1d(adjusted, half)) > 0                     # both transforms on some pairs
    pattern = (x[pairs[:, 0]] + x[pairs[:, 1]]).tocsr()
    pattern.sort_indices()
    draws = [result[i, pattern.indices[pattern.indptr[i]:pattern.indptr[i + 1]]].tolist() for i in half]
    out, info = create_pairs(x, pairs, clusters, np.random.default_rng(0), adjust=.25, half=.25, resamp=.25,
                             fixed_draws=dict(adjusted_indices=adjusted, half_indices=half,
                                              poisson_indices=half, poisson_values=draws))
    np.testing.assert_allclose(out.toarray(), result, rtol=1e-12, atol=1e-12)
    # Pre-Poisson means (size adjustment with R's column-major factor recycling, then halving).
    np.testing.assert_allclose(info['pre_poisson'].toarray(), lam, rtol=1e-12, atol=1e-12)
    assert not np.allclose(lam[adjusted], (x[pairs[adjusted, 0]] + x[pairs[adjusted, 1]]).toarray())
