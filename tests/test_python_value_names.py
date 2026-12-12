"""Public option values use Python spellings, not R ones (2026-12-01, user-approved).

R names are accepted only by the private R ports; public entry points take
'ward'/'ward_d', 'two-sided' and 'rpca_ref' and reject the R spellings.
"""
import numpy as np
import pandas as pd
import pytest

from sctidy._r.hclust import HCLUST_METHODS, LINKAGE_METHODS, r_dist, r_hclust, r_linkage_name


def test_linkage_names_map_to_r_hclust():
    assert [r_linkage_name(m) for m in LINKAGE_METHODS] == [
        'ward.D', 'single', 'complete', 'average', 'mcquitty', 'median', 'centroid', 'ward.D2']
    assert set(map(r_linkage_name, LINKAGE_METHODS)) == set(HCLUST_METHODS)
    assert not any('.' in m for m in LINKAGE_METHODS)
    x = np.random.default_rng(1).normal(size=(9, 3))
    d = r_dist(x)
    for public, r_name in (('ward', 'ward.D2'), ('ward_d', 'ward.D')):
        a, b = r_hclust(d, r_linkage_name(public)), r_hclust(d, r_name)
        for left, right in zip(a, b):
            np.testing.assert_array_equal(left, right)


def _auc():
    rng = np.random.default_rng(3)
    cells = [f'c{i}' for i in range(60)]
    auc = pd.DataFrame(rng.uniform(size=(60, 6)), index=cells, columns=[f'R{i}' for i in range(6)])
    meta = pd.DataFrame({'celltype': np.repeat(['A', 'B', 'C'], 20),
                         'sample_id': np.tile(['s1', 's2'], 30)}, index=cells)
    return auc, meta


def test_regulon_modules_accept_ward_reject_r_name():
    from sctidy.regulon.specificity import analyze_pyscenic_modules
    auc, meta = _auc()
    out = analyze_pyscenic_modules(auc, meta, row_hclust_method='ward', row_cluster_k=2)
    assert len(out['df'])
    with pytest.raises(ValueError, match='ward_d, single'):
        analyze_pyscenic_modules(auc, meta, row_hclust_method='ward.D2', row_cluster_k=2)


def test_monocle3_alternative_two_sided():
    from sctidy.trajectory.monocle3_graph_test import compute_monocle3_spatial_statistic
    rng = np.random.default_rng(5)
    w = rng.uniform(size=(8, 8))
    w = w + w.T
    np.fill_diagonal(w, 0)
    y = rng.normal(size=8)
    two = compute_monocle3_spatial_statistic(y, w, alternative='two-sided')
    greater = compute_monocle3_spatial_statistic(y, w, alternative='greater')
    less = compute_monocle3_spatial_statistic(y, w, alternative='less')
    assert two['status'] == 'OK'
    np.testing.assert_allclose(two['p_value'], 2 * min(greater['p_value'], less['p_value']))
    with pytest.raises(ValueError):
        compute_monocle3_spatial_statistic(y, w, alternative='two.sided')


def test_anchor_weight_reduction_rejects_r_name():
    from sctidy.annotation.anchor_transfer import transfer_anchor_labels
    with pytest.raises(ValueError, match='pcaproject, cca or rpca_ref'):
        transfer_anchor_labels({}, pd.Series(dtype=object), weight_reduction='rpca.ref')
