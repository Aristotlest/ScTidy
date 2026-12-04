"""Execute the two existing notebooks sequentially; verify independent ID oracles."""
import ast
import copy
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
STATS = ['base_mean', 'log2_fold_change', 'lfc_se', 'stat', 'p_value', 'fdr']


def test_sample_inference_notebooks_sequentially():
    for filename, result_name, unit, n in [
        ('pseudobulk_de_workflow.ipynb', 'de_result', 'donor', 8),
        ('paired_pseudobulk_de_workflow.ipynb', 'paired_de_result', 'patient', 12),
    ]:
        path = ROOT / 'examples' / filename
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        ids = [cell.id for cell in notebook.cells]
        assert all(ids) and len(ids) == len(set(ids))
        namespace = {'__name__': '__main__'}
        protected = None
        for index, cell in enumerate(notebook.cells):
            if cell.cell_type != 'code':
                continue
            assert all(o.output_type != 'error' for o in cell.outputs)
            tree = ast.parse(cell.source)
            assert not any(isinstance(node, ast.Assert) for node in ast.walk(tree))
            exec(compile(cell.source, f'{filename}:cell{index}', 'exec'), namespace)
            if protected is None and 'cells' in namespace:
                cells = namespace['cells']
                protected = (cells.X.copy(), cells.layers['counts'].copy(),
                             cells.obs.copy(deep=True), cells.var.copy(deep=True))
            if 'pb' in namespace and 'pb_snapshot' not in namespace:
                pb = namespace['pb']
                namespace['pb_snapshot'] = (pb.X.copy(), pb.obs.copy(deep=True),
                    copy.deepcopy(pb.uns['sctidy']['pseudobulk']['support']))

        cells, samples, pb = (namespace[key] for key in ('cells', 'samples', 'pb'))
        composition, result = namespace['composition'], namespace[result_name]
        assert len(samples) == n and samples.sample_id.is_unique
        assert samples.groupby('condition').size().to_dict() == {'control': n // 2, 'treated': n // 2}
        assert len(composition) == n * 2
        assert set(zip(composition.sample_id, composition.group)) == {
            (sample_id, group) for sample_id in samples.sample_id for group in ['T', 'B']}
        # Handwritten sample-ID masks, not a second adapter call, define the oracle.
        source = cells.layers['counts']
        assert sparse.issparse(source) and sparse.issparse(pb.X)
        support = pb.uns['sctidy']['pseudobulk']['support']
        for row in composition.itertuples(index=False):
            sample_mask = cells.obs['sample'].eq(row.sample_id).to_numpy()
            group_mask = cells.obs['cell_group'].eq(row.group).to_numpy()
            selected = sample_mask & group_mask
            total, count = int(sample_mask.sum()), int(selected.sum())
            assert row.n_cells == count == 12
            assert row.n_total == row.n_labeled == row.denominator_n == total == 24
            assert row.n_missing == 0
            assert row.proportion == count / total
            audit = support.loc[(support.sample_id == row.sample_id) & (support.group == row.group)]
            assert len(audit) == 1 and bool(audit.iloc[0].included)
            assert audit.iloc[0].n_cells == count
            position = pb.obs_names.get_loc(audit.iloc[0].pseudobulk_id)
            np.testing.assert_array_equal(pb.X[position].toarray().ravel(),
                                          np.asarray(source[selected].sum(axis=0)).ravel())
        for current, original in [(cells.X, protected[0]),
                                  (cells.layers['counts'], protected[1]),
                                  (pb.X, namespace['pb_snapshot'][0])]:
            assert (current != original).nnz == 0
        pd.testing.assert_frame_equal(cells.obs, protected[2])
        pd.testing.assert_frame_equal(cells.var, protected[3])
        pd.testing.assert_frame_equal(pb.obs, namespace['pb_snapshot'][1])
        pd.testing.assert_frame_equal(support, namespace['pb_snapshot'][2])
        included = namespace['included_samples']
        assert included.sample_id.tolist() == pb.obs.loc[pb.obs.group == 'T', 'sample_id'].tolist()
        assert len(included) == n
        assert result.feature_id.tolist() == cells.var_names.tolist() == pb.var_names.tolist()
        assert result.columns.tolist() == ['feature_id'] + STATS + ['passed_filter']
        # The existing all-zero gene must retain genuine missing statistics.
        assert result.loc[~result.passed_filter, STATS].isna().all().all()
        assert not bool(result.iloc[0].passed_filter)
        assert result.iloc[0][STATS].isna().all()
        expected_filter = (pb.X[pb.obs.group.eq('T').to_numpy()].toarray() >= 10).sum(axis=0) >= 2
        np.testing.assert_array_equal(result.passed_filter, expected_filter)
        assert result.attrs['reference'] == 'control'
        assert result.attrs['contrast'] == 'treated'
        assert result.attrs['log2_fold_change'] == 'contrast/reference'
        assert result.attrs['group'] == 'T'
        assert result.attrs['sample_ids'] == included.sample_id.tolist()
        assert 'this group and contrast' in result.attrs['fdr_scope']
        if unit == 'donor':
            assert samples.donor.nunique() == 8
            assert not samples.donor.duplicated().any()
        else:
            assert samples.patient.nunique() == 6
            assert samples.groupby(['patient', 'condition']).size().eq(1).all()
            assert samples.groupby('patient').condition.nunique().eq(2).all()
            assert result.attrs['n_pairs'] == 6
            assert result.attrs['model'] == 'subject_fixed_effect + condition'
