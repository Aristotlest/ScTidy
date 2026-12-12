"""Exact upstream oracles and isolation tests for the internal FCM closure."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch
import warnings

import numpy as np
import pandas as pd
try:  # upstream scikit-fuzzy is an optional oracle only
    from skfuzzy.cluster import cmeans as upstream
    import skfuzzy
except ModuleNotFoundError:
    upstream = skfuzzy = None
from sctidy._vendor import fcm
from sctidy.stats import timecourse_analysis as adapter


ROOT = Path(__file__).resolve().parents[1]


def fixture():
    rng = np.random.default_rng(20261108)
    return pd.DataFrame(np.vstack([rng.normal(size=(25, 5)), np.zeros((1, 5))]),
                        index=[f'g{i}' for i in range(26)],
                        columns=['t10', 't2', 't0', 't9', 't1'])


class TestVendorFCM(unittest.TestCase):
    @unittest.skipIf(skfuzzy is None, 'optional upstream scikit-fuzzy (oracle) not installed')
    def test_raw_seven_slots_18_cases(self):
        state = np.random.get_state()
        try:
            rng = np.random.default_rng(20261108)
            for seed in [0, 77, 2**32 - 1]:
                for m in [1.5, 2., 3.]:
                    for cap in [1, 100]:
                        with self.subTest(seed=seed, m=m, maxiter=cap):
                            data = rng.normal(size=(5, 23))
                            before = data.copy()
                            a = upstream(data, 3, m, 1e-5, cap, seed=seed)
                            b = fcm.cmeans(data, 3, m, 1e-5, cap, seed=seed)
                            self.assertEqual(len(a), 7)
                            self.assertEqual(len(b), 7)
                            for av, bv in zip(a, b):
                                np.testing.assert_array_equal(av, bv, strict=True)
                            np.testing.assert_array_equal(data, before)
        finally:
            np.random.set_state(state)

    @unittest.skipIf(skfuzzy is None, 'optional upstream scikit-fuzzy (oracle) not installed')
    def test_full_adapter_old_new_exact(self):
        # Recreate only the old import boundary; use the unchanged adapter body.
        source = (ROOT / 'sctidy' / 'stats' / 'timecourse_analysis.py').read_text()
        old = source.replace('from sctidy._vendor import fcm as skfuzzy', 'import skfuzzy').replace(
            'from sctidy._vendor.fcm import cmeans', 'from skfuzzy.cluster import cmeans')
        self.assertNotEqual(source, old)
        ns = {}
        exec(compile(old, 'old_backend_adapter', 'exec'), ns)
        x = fixture(); before = x.copy(deep=True)
        options = [dict(), dict(m=2), dict(m=2, max_iter=1),
                   dict(m=2, min_membership=0), dict(m=2, min_membership=1)]
        first = adapter.run_mfuzz(x, n_clusters=3, m=2)
        options.append(dict(m=2, min_membership=float(first['clusters']['membership'].iloc[0])))
        for seed in [None, 0, 77, 2**32 - 1]:
            for opts in options:
                args = dict(n_clusters=3, **opts)
                if seed is not None:
                    args['random_seed'] = seed
                state = np.random.get_state()
                with self.subTest(seed=seed, options=opts):
                    with warnings.catch_warnings(record=True) as wa:
                        warnings.simplefilter('always')
                        a = ns['run_mfuzz'](x, **args)
                    with warnings.catch_warnings(record=True) as wb:
                        warnings.simplefilter('always')
                        b = adapter.run_mfuzz(x, **args)
                    self.assertEqual([(w.category, str(w.message)) for w in wa],
                                     [(w.category, str(w.message)) for w in wb])
                    self.assertEqual(list(a), list(b))
                    for key in a:
                        if isinstance(a[key], pd.DataFrame):
                            # Exact order, labels, dtype and NA positions; no sorting.
                            pd.testing.assert_frame_equal(a[key], b[key], check_exact=True)
                        else:
                            self.assertEqual(list(a[key]), list(b[key]))
                            for k in a[key]:
                                np.testing.assert_array_equal(a[key][k], b[key][k], strict=True)
                    for v, w in zip(state, np.random.get_state()):
                        np.testing.assert_array_equal(v, w)
                    pd.testing.assert_frame_equal(x, before, check_exact=True)

    def test_original_adapter_only_import_and_provenance_changes(self):
        # The legacy provenance strings intentionally remain stable.
        out = adapter.run_mfuzz(fixture(), n_clusters=3)
        self.assertEqual(out['diagnostics']['backend'], 'skfuzzy.cluster.cmeans')
        self.assertEqual(out['diagnostics']['backend_version'], '0.5.0')

    def test_fresh_process_blocks_external_skfuzzy(self):
        child = r'''
import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'skfuzzy' or fullname.startswith('skfuzzy.'):
            raise ImportError('external skfuzzy forbidden')
sys.meta_path.insert(0, Block())
import numpy as np, pandas as pd
from sctidy.stats.timecourse_analysis import run_mfuzz
x = pd.DataFrame(np.random.default_rng(20261108).normal(size=(25, 5)))
before = x.copy(deep=True)
state = np.random.get_state()
out = run_mfuzz(x, n_clusters=3, m=2)
assert out['membership'].shape == (25, 3)
assert np.isfinite(out['membership']).all().all()
np.testing.assert_allclose(out['membership'].sum(axis=1), 1)
for a,b in zip(state, np.random.get_state()): np.testing.assert_array_equal(a,b)
pd.testing.assert_frame_equal(x,before,check_exact=True)
assert not any(k == 'skfuzzy' or k.startswith('skfuzzy.') for k in sys.modules)
print('PASS fresh-process run_mfuzz; external skfuzzy blocked')
'''
        result = subprocess.run([sys.executable, '-B', '-c', child], cwd=ROOT,
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('PASS fresh-process', result.stdout)

    @unittest.skipIf(skfuzzy is None, 'optional upstream scikit-fuzzy (oracle) not installed')
    def test_manifest_and_upstream_function_source(self):
        vendor = ROOT / 'sctidy' / '_vendor/fcm'
        manifest = json.loads((vendor / 'source-manifest.json').read_text())
        self.assertTrue(manifest['archive_verified'])
        self.assertTrue(manifest['archive_url'].startswith('https://files.pythonhosted.org/'))
        for name, digest in manifest['files'].items():
            self.assertEqual(hashlib.sha256((vendor/name).read_bytes()).hexdigest(), digest, name)
        upstream_file = Path(skfuzzy.__file__).parent / 'cluster/_cmeans.py'
        src = upstream_file.read_text(); vend = (vendor/'_cmeans.py').read_text()
        funcs = lambda text: {n.name: ast.get_source_segment(text, n)
                              for n in ast.parse(text).body if isinstance(n, ast.FunctionDef)}
        original, copied = funcs(src), funcs(vend)
        self.assertEqual(list(copied), manifest['selected_functions'])
        for name in copied:
            self.assertEqual(copied[name], original[name])
        self.assertEqual((vendor/'normalize_columns.py').read_bytes(),
                         (upstream_file.parent/'normalize_columns.py').read_bytes())


if __name__ == '__main__':
    unittest.main()
