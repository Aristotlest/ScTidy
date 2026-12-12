"""Bounded synthetic equivalence checks; no real data or environment writes.

The harmonypy 0.0.10 oracle is resolved in this order:

1. ``HARMONY_EVIDENCE_DIR/harmonypy-0.0.10.tar.gz`` (sha256-pinned source
   archive);
2. the installed ``harmonypy`` distribution, accepted only when its version is
   exactly 0.0.10 and the bytes of ``harmonypy/harmony.py`` match the pinned
   wheel RECORD hash (checked against the installed RECORD entry as well);
3. otherwise the module is skipped.

The oracle source is executed in a separate namespace; ``harmonypy`` itself
is never imported.  The adapter-level equivalence runs the current adapter
with the oracle substituted for the vendored backend.
"""
import ast
import base64
from datetime import datetime
import hashlib
import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import unittest
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[2]
PINNED_VERSION = '0.0.10'
PINNED_ARCHIVE_SHA256 = '27bd39a6f9ada1708ffa577e46c9b7363d1e2fd62740e477ce11fd61819a54df'
# Wheel RECORD hash of harmonypy/harmony.py: urlsafe base64 sha256, no padding.
PINNED_RECORD_HASH = 'SumZW1Qlv_n5mLQc2EKqgW5BMa9p8SUdkLTNS3KLYQU'
PINNED_RECORD_SIZE = 12783
_evidence = os.environ.get('HARMONY_EVIDENCE_DIR', '').strip()
ROOT = Path(_evidence) if _evidence else None


def record_hash(data):
    return base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode()


def archive_oracle():
    """Source from the pinned archive, or None when the archive is absent."""
    archive = ROOT / 'harmonypy-0.0.10.tar.gz' if ROOT is not None else None
    if archive is None or not archive.is_file():
        return None
    # Oracle is loaded directly from the pinned archive, never from the prototype.
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == PINNED_ARCHIVE_SHA256
    with tarfile.open(archive) as handle:
        source = handle.extractfile('harmonypy-0.0.10/harmonypy/harmony.py').read().decode()
    return source, ROOT


def installed_oracle():
    """(source, directory) of the hash-checked installed harmonypy, or a skip reason."""
    try:
        dist = importlib.metadata.distribution('harmonypy')
    except importlib.metadata.PackageNotFoundError:
        return 'harmonypy is not installed'
    if dist.version != PINNED_VERSION:
        return f'installed harmonypy is {dist.version}, not {PINNED_VERSION}'
    entries = [f for f in (dist.files or ()) if f.as_posix() == 'harmonypy/harmony.py']
    if len(entries) != 1 or entries[0].hash is None or entries[0].hash.mode != 'sha256':
        return 'installed harmonypy RECORD has no sha256 entry for harmonypy/harmony.py'
    entry = entries[0]
    if entry.hash.value != PINNED_RECORD_HASH or entry.size != PINNED_RECORD_SIZE:
        return 'installed harmonypy RECORD entry differs from the pinned 0.0.10 wheel'
    path = Path(entry.locate())
    data = path.read_bytes() if path.is_file() else b''
    if record_hash(data) != entry.hash.value or len(data) != entry.size:
        return 'installed harmonypy/harmony.py does not match its RECORD entry'
    return data.decode(), path.parent


resolved = archive_oracle()
if resolved is None:
    resolved = installed_oracle()
    if isinstance(resolved, str):
        raise unittest.SkipTest(
            'No harmonypy 0.0.10 oracle: set HARMONY_EVIDENCE_DIR to the pinned '
            'source archive, or install the pinned harmonypy 0.0.10 (' + resolved + ')')
official_source, ORACLE_DIR = resolved
sys.path.insert(0, str(PROJECT))
import numpy as np
import pandas as pd
from sctidy.integration import harmony as adapter
from sctidy._vendor import harmony as vendor_package
from sctidy._vendor.harmony import harmony as internal


def load(name, source, directory=None):
    module = type(sys)(name)
    module.__file__ = str((directory or ORACLE_DIR) / (name + '.py'))
    sys.modules[name] = module
    exec(compile(source, module.__file__, 'exec'), module.__dict__)
    return module


oracle = load('official_archive_namespace', official_source)
contract_source = (PROJECT / 'tests/integration/test_sc_integration.py').read_text()
# Retarget mocks only; retain the original boundary assertions.
# Contract mocks already point to the production vendor.
contracts = load('contract_namespace', contract_source, PROJECT / 'tests' / 'integration')
fixture = contracts.fixture


def exact(a, b, path='root'):
    if isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and a.dtype == b.dtype and a.shape == b.shape, path
        np.testing.assert_array_equal(a, b, err_msg=path, strict=True)
    elif isinstance(a, (pd.DataFrame, pd.Series)):
        if isinstance(a, pd.DataFrame):
            pd.testing.assert_frame_equal(a, b, check_exact=True)
        else:
            pd.testing.assert_series_equal(a, b, check_exact=True)
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for k in a:
            exact(a[k], b[k], path + '.' + str(k))
    elif isinstance(a, (tuple, list)):
        assert type(a) is type(b) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            exact(x, y, path + '[' + str(i) + ']')
    elif callable(a):
        # Bound methods differ by namespace/instance; their source is separately byte checked.
        assert callable(b) and a.__name__ == b.__name__, path
    else:
        assert type(a) is type(b) and (a == b or (isinstance(a, float) and np.isnan(a) and np.isnan(b))), path


def adata_exact(a, b):
    exact(a.X, b.X)
    exact(a.obs, b.obs); exact(a.var, b.var); exact(a.uns, b.uns)
    for slot in ('obsm', 'varm', 'layers', 'obsp', 'varp'):
        exact(dict(getattr(a, slot)), dict(getattr(b, slot)), slot)
    exact(a.raw.X, b.raw.X); exact(a.raw.var, b.raw.var)
    exact(a.obs_names, b.obs_names) if not isinstance(a.obs_names, pd.Index) else pd.testing.assert_index_equal(a.obs_names, b.obs_names, exact=True)


class FrozenClock:
    """Fixed clock for history timestamps, the only wall-clock field in uns."""
    @staticmethod
    def now(tz=None):
        return datetime(2000, 1, 1, tzinfo=tz)


class ActualTests(unittest.TestCase):
    def test_source(self):
        self.assertEqual((PROJECT/'sctidy'/'_vendor/harmony/harmony.py').read_bytes(), official_source.encode())
        names = [n.name for n in ast.parse(official_source).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
        self.assertEqual(set(names), {'run_harmony','Harmony','safe_entropy','moe_correct_ridge'})

    def test_complete_algorithm_states(self):
        rng = np.random.default_rng(480)
        for seed in (0, 7, 29):
            for encoding in ('strings', 'categorical'):
                for explicit in (False, True):
                    n = 90 if not explicit else 36
                    z = rng.normal(size=(5, n)) + 2
                    labels = ['a' if i % 2 else 'b' for i in range(n)]
                    meta = pd.DataFrame({'batch': labels if encoding == 'strings' else pd.Categorical(labels, categories=['b','a'])})
                    kw = dict(random_state=seed, verbose=False, max_iter_harmony=2, max_iter_kmeans=3)
                    if explicit:
                        kw.update(nclust=3, theta=1.7, lamb=0.8, sigma=0.2)
                    a = oracle.run_harmony(z.copy(), meta.copy(deep=True), ['batch'], **kw)
                    b = internal.run_harmony(z.copy(), meta.copy(deep=True), ['batch'], **kw)
                    exact(vars(a), vars(b), f'{seed}/{encoding}/{explicit}')
                    exact(a.Z_corr, b.Z_corr)

    def test_actual_adapter_full_equivalence(self):
        from sctidy.core.tidy_object import sctidy_object
        for dtype in (np.float32, np.float64, np.int32):
            for wrapped in (False, True):
                for inplace in (False, True):
                    a = fixture()
                    a.obsm['X_pca'] = (np.abs(a.obsm['X_pca']) + 1).astype(dtype)
                    a.uns['nested'] = {'table': pd.DataFrame({'x':[{'v':[1]}]}), 'array': np.array([{'v':[2]}],dtype=object)}
                    a.uns['sctidy'] = {'custom': {'ids':[1,2]}}
                    b = a.copy()
                    aa = sctidy_object(a) if wrapped else a
                    bb = sctidy_object(b) if wrapped else b
                    kw = dict(batch_column='batch', inplace=inplace, random_seed=7, max_iter_harmony=2, max_iter_kmeans=3)
                    state = np.random.get_state()
                    with patch('sctidy.core.history.datetime', FrozenClock):
                        # Current adapter with the oracle substituted at its import of the vendored backend.
                        with patch.dict(sys.modules, {'sctidy._vendor.harmony.harmony': oracle}), \
                                patch.object(vendor_package, 'harmony', oracle), \
                                patch.object(internal, 'run_harmony', side_effect=AssertionError('vendored backend used')), \
                                patch.object(oracle, 'run_harmony', wraps=oracle.run_harmony) as spy:
                            x = adapter.run_harmony(aa, **kw)
                        self.assertEqual(spy.call_count, 1)
                        y = adapter.run_harmony(bb, **kw)
                    exact(state, np.random.get_state())
                    self.assertEqual(x is aa, inplace); self.assertEqual(y is bb, inplace)
                    adata_exact(x.adata if wrapped else x, y.adata if wrapped else y)
                    adata_exact(a, b)

    def test_failure_rng_and_atomicity(self):
        a = fixture(); old = a.copy(); state = np.random.get_state()
        def broken(z, meta, *args, **kw):
            z[:] = 0; meta.iloc[0,0] = 'mutation'; np.random.seed(123)
            raise RuntimeError('intentional')
        with patch.object(internal,'run_harmony',side_effect=broken):
            with self.assertRaises(RuntimeError):
                adapter.run_harmony(a,batch_column='batch',inplace=True)
        adata_exact(a,old); exact(state,np.random.get_state())

    def test_fresh_blocked_process(self):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        result = subprocess.run([sys.executable,'-B',str(PROJECT/'tests/harmony_fresh_process.py')], env=env, capture_output=True,text=True,timeout=90)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        self.assertIn('ACTUAL_RUN_OK',result.stdout)


def suite():
    result = unittest.TestSuite()
    # Do not rerun downstream UMAP/neighbors or Scanpy PCA chains.
    excluded = {'test_real_backend_roundtrip_downstream', 'test_native_scanpy_custom_pca_is_protected','test_pca_physical_family_boundaries'}
    for name in unittest.defaultTestLoader.getTestCaseNames(contracts.HarmonyTests):
        if name not in excluded:
            result.addTest(contracts.HarmonyTests(name))
    result.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(ActualTests))
    return result

if __name__ == '__main__':
    r = unittest.TextTestRunner(verbosity=2).run(suite())
    sys.exit(not r.wasSuccessful())
