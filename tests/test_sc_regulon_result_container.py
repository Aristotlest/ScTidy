"""Named-container integration with synthetic inputs and the native regulon backends."""
import ast
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from sctidy.sc_regulon_inference import run_pyscenic_aucell, run_pyscenic_grn

ROOT = Path(__file__).resolve().parents[1]


def fixture():
    rng = np.random.default_rng(20261105)
    a, b = rng.poisson(5, 32), rng.poisson(7, 32)
    expression = pd.DataFrame({
        'TF_A': a, 'TF_B': b, 'g0': 3*a + rng.poisson(1, 32),
        'g1': 2*b + rng.poisson(1, 32), 'g2': a+b+rng.poisson(2, 32),
        'g3': rng.poisson(5, 32), 'g4': np.full(32, 3),
        'g5': np.zeros(32, dtype=int),
    }, index=[f'synthetic_cell_{i:02d}' for i in range(32)])
    membership = pd.DataFrame({
        'regulon': ['TF_A(+)'] * 5, 'tf': ['TF_A'] * 5,
        'target': [f'g{i}' for i in range(5)], 'weight': [1., 2., 1., 1., 1.],
    })
    return expression, membership


class Sources(unittest.TestCase):
    def test_notebooks_are_named_containers_without_saves(self):
        forbidden = {'open', 'save', 'savefig', 'dump', 'dumps', 'write', 'write_text',
                     'write_bytes', 'to_csv', 'to_pickle', 'to_parquet', 'to_excel',
                     'to_hdf', 'to_feather', 'to_json', 'to_loom', 'write_loom'}
        for name, keys in [('regulon_grn_workflow.ipynb', {'adjacency'}),
                           ('regulon_aucell_workflow.ipynb', {'regulons', 'auc'})]:
            nb = json.loads((ROOT / 'examples' / name).read_text())
            code = []
            for cell in nb['cells']:
                if cell['cell_type'] == 'code':
                    # Saved outputs are allowed (executed tutorials); errors are not.
                    self.assertFalse([o for o in cell['outputs'] if o['output_type'] == 'error'])
                    code.append(''.join(cell['source']))
            tree = ast.parse('\n'.join(code))
            assigned = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    func = node.func
                    call_name = func.attr if isinstance(func, ast.Attribute) else getattr(func, 'id', '')
                    self.assertNotIn(call_name, forbidden)
                if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
                    if isinstance(node.value, ast.Name) and node.value.id == 'result':
                        assigned.add(ast.literal_eval(node.slice))
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                    self.assertNotIn(node.id, {'network', 'auc', 'regulons'})
            self.assertEqual(assigned, keys)
            # Native backends: no legacy Dask selection is required anywhere in the notebooks.
            self.assertNotIn('DASK_DATAFRAME__QUERY_PLANNING', json.dumps(nb))

    def test_documentation_examples_do_not_save(self):
        text = (ROOT / 'docs' / 'REGULON_INFERENCE.md').read_text()
        self.assertIn('## One named result container, without automatic saves', text)
        section = text.split('## One named result container, without automatic saves', 1)[1]
        for block in section.split('```python\n')[1:]:
            tree = ast.parse(block.split('```')[0])
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    func = node.func
                    name = func.attr if isinstance(func, ast.Attribute) else getattr(func, 'id', '')
                    self.assertFalse(name.startswith(('to_', 'write', 'save')) or name in {'open', 'dump'})


class Native(unittest.TestCase):
    def compose(self, stages):
        expression, membership = fixture()
        original_x, original_r = expression.copy(deep=True), membership.copy(deep=True)
        tf_names = ['TF_A', 'TF_B']
        result = {}
        previous_cwd = Path.cwd()
        with tempfile.TemporaryDirectory(prefix='sctidy-result-container-') as directory:
            cwd = Path(directory)
            try:
                os.chdir(cwd)
                # Observe temporary I/O inside this directory; algorithms are not patched.
                with patch.object(tempfile, 'tempdir', str(cwd)):
                    if 'adjacency' in stages:
                        result['adjacency'] = run_pyscenic_grn(
                            expression, tf_names=tf_names, expression_scale='counts',
                            method='grnboost2', random_seed=42, n_jobs=1)
                        self.assertEqual(set(result), {'adjacency'})
                    if 'auc' in stages:
                        result['regulons'] = membership.copy(deep=True)
                        result['auc'] = run_pyscenic_aucell(
                            expression, result['regulons'], expression_scale='counts',
                            auc_threshold=0.5, noweights=False, normalize=False,
                            random_seed=42, n_jobs=1)
                    expected = set(stages) | ({'regulons'} if 'auc' in stages else set())
                    self.assertEqual(set(result), expected)
                    self.assertTrue(all(isinstance(v, pd.DataFrame) for v in result.values()))
                    self.assertEqual(list(cwd.rglob('*')), [], 'result files or backend temporary artifacts remain')
                    if 'auc' in stages:
                        self.assertEqual(list(result['auc'].index), list(expression.index))
                        self.assertEqual(list(result['auc'].columns), ['TF_A(+)'])
                        pd.testing.assert_frame_equal(result['regulons'], original_r, check_exact=True)
                    if 'adjacency' in stages:
                        self.assertEqual(list(result['adjacency'].columns), ['TF', 'target', 'importance'])
                        self.assertGreater(len(result['adjacency']), 0)
                    pd.testing.assert_frame_equal(expression, original_x, check_exact=True)
                    pd.testing.assert_frame_equal(membership, original_r, check_exact=True)
                    self.assertEqual(tf_names, ['TF_A', 'TF_B'])
            finally:
                os.chdir(previous_cwd)

    def test_grn_only(self):
        self.compose(['adjacency'])

    def test_aucell_with_supplied_membership(self):
        self.compose(['auc'])

    def test_independent_calls_accumulate(self):
        self.compose(['adjacency', 'auc'])


if __name__ == '__main__':
    unittest.main()
