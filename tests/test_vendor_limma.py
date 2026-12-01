"""Synthetic-only tests; no R execution and no installed pylimma dependency."""
import ast
import copy
import hashlib
import importlib
import importlib.util
import json
import os
import subprocess
from pathlib import Path
import sys
import types
import unittest

import _paths
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from sctidy._vendor.limma import voom, lm_fit, contrasts_fit, e_bayes

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / 'sctidy' / '_vendor/limma'
REFERENCE_ROOT = _paths.directory('SCTIDY_LIMMA_REFERENCE_ROOT', 'limma_reference_root')
SRC = REFERENCE_ROOT / 'source/pylimma-0.3.0/pylimma'
REPORT = {}


def synthetic():
    rng = np.random.default_rng(20261108)
    ng, ns = 400, 8
    group = np.repeat([0, 1], 4)
    design = np.column_stack([1 - group, group]).astype(float)
    lib_size = np.array([8, 10, 12, 9, 11, 8, 13, 10], dtype=float) * 1e6
    base = np.exp(rng.uniform(np.log(20), np.log(300), ng))
    effect = np.ones((ng, ns))
    effect[:40, 4:] = 4
    effect[40:80, 4:] = 0.25
    mu = base[:, None] * lib_size[None, :] / 1e7 * effect
    counts = rng.negative_binomial(30, 30 / (30 + mu))
    return counts, design, lib_size


def chain(api, counts, design, lib_size, contrast=None):
    contrast = np.array([[-1.], [1.]]) if contrast is None else contrast
    v = api[0](counts, design=design, lib_size=lib_size, normalize_method='none', plot=False)
    fit = api[1](v, design=design)
    con = api[2](fit, contrast)
    moderated = api[3](con, trend=False, robust=False)
    return v, fit, con, moderated


def original_api():
    # A deliberately named source-only namespace, not an installed-package claim.
    # __init__.py is not executed; original submodule bytes remain untouched.
    name = 'upstream_reference'
    package = types.ModuleType(name)
    package.__path__ = [str(SRC)]
    package.__package__ = name
    package.__spec__ = importlib.util.spec_from_loader(name, loader=None, is_package=True)
    sys.modules[name] = package
    return [getattr(importlib.import_module(name + '.' + m), f)
            for m, f in [('voom', 'voom'), ('lmfit', 'lm_fit'),
                         ('contrasts', 'contrasts_fit'), ('ebayes', 'e_bayes')]]


class VendorLimmaTests(unittest.TestCase):
    def test_01_native_chain_and_inputs(self):
        c, x, lib = synthetic()
        before = [a.copy() for a in (c, x, lib)]
        # Compare modules imported by the native chain itself, so earlier tests in
        # the same process that loaded matplotlib cannot cause a false failure.
        modules_before = set(sys.modules)
        v, fit, con, e = chain([voom, lm_fit, contrasts_fit, e_bayes], c, x, lib)
        new_modules = set(sys.modules) - modules_before
        for a, b in zip((c, x, lib), before):
            assert_array_equal(a, b)
        self.assertEqual(v['weights'].shape, c.shape)
        self.assertTrue(np.all(np.isfinite(v['weights']) & (v['weights'] > 0)))
        self.assertGreater(np.ptp(v['weights']), 0)
        assert_allclose(v['E'], np.log2((c + 0.5) / (lib[None, :] + 1) * 1e6), rtol=0, atol=0)
        assert_array_equal(fit['df_residual'], np.full(c.shape[0], 6.))
        self.assertTrue(np.all(np.isfinite(e['t'])))
        self.assertTrue(np.all((e['p_value'] >= 0) & (e['p_value'] <= 1)))
        self.assertTrue(np.all(e['df_total'] >= e['df_residual']))
        self.assertTrue(np.all(e['s2_post'] > 0))
        self.assertTrue(np.all(e['coefficients'][:40, 0] > 0))
        self.assertTrue(np.all(e['coefficients'][40:80, 0] < 0))
        # Independent weighted least squares algebra, not a limma/R oracle.
        beta = np.vstack([np.linalg.lstsq(x * np.sqrt(w[:, None]), y * np.sqrt(w), rcond=None)[0]
                          for y, w in zip(v['E'], v['weights'])])
        assert_allclose(fit['coefficients'], beta, rtol=2e-12, atol=2e-12)
        assert_allclose(con['coefficients'][:, 0], beta[:, 1] - beta[:, 0], rtol=2e-12, atol=2e-12)
        REPORT['native'] = {'genes': 400, 'samples': 8, 'independent_replicates_per_condition': 4,
                            'residual_df': 6, 'weight_min': float(v['weights'].min()),
                            'weight_max': float(v['weights'].max()),
                            'median_logFC_up': float(np.median(e['coefficients'][:40])),
                            'median_logFC_down': float(np.median(e['coefficients'][40:80])),
                            'inputs_unchanged': True, 'independent_WLS_algebra': True}
        self.assertNotIn('pylimma', sys.modules)
        self.assertFalse(any(m.startswith('matplotlib') for m in new_modules))

    def test_02_contrast_sign_and_permutation(self):
        c, x, lib = synthetic()
        api = [voom, lm_fit, contrasts_fit, e_bayes]
        *_, e = chain(api, c, x, lib)
        *_, rev = chain(api, c, x, lib, np.array([[1.], [-1.]]))
        assert_allclose(e['coefficients'], -rev['coefficients'], atol=1e-13)
        assert_allclose(e['t'], -rev['t'], atol=1e-12)
        assert_allclose(e['p_value'], rev['p_value'], rtol=1e-12)
        perm = np.array([4, 0, 6, 2, 7, 1, 5, 3])
        *_, moved = chain(api, c[:, perm], x[perm], lib[perm])
        for key in ('coefficients', 't', 'p_value', 's2_post'):
            assert_allclose(e[key], moved[key], rtol=1e-10, atol=1e-12)

    @unittest.skipUnless(SRC.is_dir(), 'Original source fixture is external; set SCTIDY_LIMMA_REFERENCE_ROOT')
    def test_03_original_source_equivalence(self):
        c, x, lib = synthetic()
        own = chain([voom, lm_fit, contrasts_fit, e_bayes], c, x, lib)
        reference = chain(original_api(), c, x, lib)
        checked = []
        for i, (a, b, keys) in enumerate(zip(own, reference,
                [('E', 'weights'), ('coefficients', 'sigma', 'df_residual', 'stdev_unscaled'),
                 ('coefficients', 'stdev_unscaled'),
                 ('coefficients', 't', 'p_value', 's2_post', 'df_total', 'F', 'F_p_value')])):
            for key in keys:
                assert_allclose(a[key], b[key], rtol=0, atol=0, equal_nan=True)
                checked.append(f'{i}:{key}')
        REPORT['source_equivalence'] = {'namespace': 'upstream_reference', 'exact_numeric_slots': checked,
                                         'independent_R_validation': False}

    def test_04_closure_and_algorithm_bytes(self):
        manifest = json.loads((VENDOR / 'MANIFEST.json').read_text())
        vendors = VENDOR
        external = set()
        checked = 0
        for entry in manifest['files']:
            path = ROOT / 'sctidy' / entry['path']  # manifest paths are package-relative
            current = path.read_text()
            self.assertEqual(hashlib.sha256(current.encode()).hexdigest(), entry['current_sha256'])
            tree = ast.parse(current)
            if (SRC / path.name).is_file():
                old = (SRC / path.name).read_text()
                self.assertEqual(hashlib.sha256(old.encode()).hexdigest(), entry['original_sha256'])
                orig = {n.name: n for n in ast.parse(old).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
                for n in tree.body:
                    if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                        if path.stem == 'voom' and n.name in ('_normalize_between_arrays', '_draw_voom_trend'):
                            continue
                        self.assertEqual(ast.get_source_segment(current, n), ast.get_source_segment(old, orig[n.name]))
                        checked += 1
            for n in ast.walk(tree):
                if isinstance(n, ast.ImportFrom):
                    if n.level:
                        self.assertTrue((vendors / (n.module + '.py')).exists(), n.module)
                        target = ast.parse((vendors / (n.module + '.py')).read_text())
                        defined = {v.id for v in ast.walk(target) if isinstance(v, ast.Name) and isinstance(v.ctx, ast.Store)}
                        defined.update(v.name for v in target.body if isinstance(v, (ast.FunctionDef, ast.ClassDef)))
                        for alias in n.names:
                            self.assertIn(alias.name, defined)
                    else:
                        external.add(n.module.split('.')[0])
                elif isinstance(n, ast.Import):
                    external.update(a.name.split('.')[0] for a in n.names)
        for name in ('LICENSE', 'NOTICE'):
            expected = manifest['production_additional_files'][name]
            self.assertEqual(hashlib.sha256((vendors / name).read_bytes()).hexdigest(), expected)
            if (SRC.parent / name).is_file():
                upstream, vendored = (SRC.parent / name).read_bytes(), (vendors / name).read_bytes()
                if name == 'NOTICE':
                    # Upstream NOTICE kept byte-for-byte, followed by one ScTidy section.
                    self.assertTrue(vendored.startswith(upstream))
                    self.assertTrue(vendored[len(upstream):].startswith(b'\nScTidy vendoring note'))
                else:
                    self.assertEqual(vendored, upstream)
        REPORT['closure'] = {'modules': len(manifest['files']),
                             'lines': sum(f['lines'] for f in manifest['files']),
                             'bytes': sum(f['bytes'] for f in manifest['files']),
                             'unchanged_functions_and_classes': checked,
                             'external_import_roots': sorted(external)}
        REPORT['R_static_oracle'] = {'fixture_files': len(list((SRC.parent / 'tests/fixtures').glob('*'))),
                                     'status': 'not bundled in sdist; not validated against R'}

    def test_05_explicit_scope_rejection(self):
        c, x, lib = synthetic()
        with self.assertRaises(NotImplementedError):
            voom(c, x, lib_size=lib, normalize_method='quantile')
        with self.assertRaises(NotImplementedError):
            voom(c, x, lib_size=lib, plot=True)


    def test_06_external_pylimma_import_blocked(self):
        # A fresh process proves imports cannot be satisfied by cached modules.
        script = """
import importlib.abc
import sys
class RejectExternal(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'pylimma' or fullname.startswith('pylimma.'):
            raise ImportError('External pylimma deliberately blocked')
sys.meta_path.insert(0, RejectExternal())
from tests.test_vendor_limma import synthetic, chain
from sctidy._vendor.limma import voom, lm_fit, contrasts_fit, e_bayes
c, x, lib = synthetic()
chain([voom, lm_fit, contrasts_fit, e_bayes], c, x, lib)
assert not any(k == 'pylimma' or k.startswith('pylimma.') for k in sys.modules)
# Fresh process: importing and running the vendored chain must not load matplotlib.
assert not any(k == 'matplotlib' or k.startswith('matplotlib.') for k in sys.modules)
print('BLOCKED_EXTERNAL_PYLIMMA_CHAIN_PASS')
"""
        # tests may be a namespace package; load the test helper by filename instead.
        script = script.replace('from tests.test_vendor_limma import synthetic, chain',
            "import runpy\nsys.path.insert(0, 'tests')\nhelpers = runpy.run_path('tests/test_vendor_limma.py')\nsynthetic, chain = helpers['synthetic'], helpers['chain']")
        result = subprocess.run([sys.executable, '-B', '-c', script], cwd=ROOT,
                                capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('BLOCKED_EXTERNAL_PYLIMMA_CHAIN_PASS', result.stdout)

    def test_07_invalid_input_boundaries(self):
        c, x, lib = synthetic()
        negative = c.astype(float); negative[0, 0] = -1
        missing = c.astype(float); missing[0, 0] = np.nan
        for bad in (negative, missing, c[:1]):
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                voom(bad, x, lib_size=lib)
        with self.assertRaises(ValueError):
            voom(c, x, lib_size=lib[:-1])
        with self.assertRaises(ValueError):
            voom(c, x[:-1], lib_size=lib)
        v = voom(c, x, lib_size=lib)
        fit = lm_fit(v, design=x)
        with self.assertRaises(ValueError):
            contrasts_fit(fit, np.ones((3, 1)))


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(VendorLimmaTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    REPORT['tests'] = {'run': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors)}
    print(json.dumps(REPORT, indent=2))
    raise SystemExit(not result.wasSuccessful())
