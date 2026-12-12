"""IDEs see the public API statically: top-level exports, signatures and result types.

Editors complete and check code without running it: jedi (Spyder, pylsp-based editors)
and pyright (VS Code's Pylance) read the source. Lazy exports, decorators and inferred
return types can hide or mistype the API there although it works at runtime, e.g. an
AnnData-typed result makes ``obj.find_clusters()`` an error in VS Code.
"""
import ast
import importlib
import inspect
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

import sctidy

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / 'docs/api_manifest.json').read_text())


def _public_functions():
    found = []
    for module, entry in MANIFEST.items():
        if any(part.startswith('_') for part in module.split('.')):
            continue
        loaded = importlib.import_module('sctidy.' + module)
        for name in entry['public']:
            value = getattr(loaded, name, None)
            if callable(value) and not inspect.isclass(value):
                found.append((module, name, value))
    return found


FUNCTIONS = _public_functions()


def _type_checking_imports():
    tree = ast.parse((ROOT / 'sctidy/__init__.py').read_text())
    for node in tree.body:
        if isinstance(node, ast.If) and getattr(node.test, 'id', None) == 'TYPE_CHECKING':
            return {alias.asname or alias.name: 'sctidy.' + item.module.removeprefix('sctidy.')
                    for item in node.body if isinstance(item, ast.ImportFrom) for alias in item.names}
    return {}


def test_type_checking_block_mirrors_lazy_exports():
    # The lazy table serves the runtime; the TYPE_CHECKING imports serve static tools.
    assert _type_checking_imports() == sctidy._LAZY_EXPORTS


# Typical session: every call is valid, and each result is a sctidy_object.
SESSION = '''
import sctidy as st
from sctidy.qc.metrics import calculate_qc

obj = st.read_visium('outs', sample_id='s1')
obj = calculate_qc(obj, source='counts')
obj = st.normalize_log1p(obj, source='counts')
obj = st.select_highly_variable(obj, source='lognorm', n_top_genes=2000)
obj = st.scale_data(obj, source='lognorm')
obj = st.run_pca(obj, source='scaled')
obj = st.build_neighbors(obj, reduction='pca')
obj = st.find_clusters(obj)
obj = st.run_seurat_umap(obj)
obj = obj.normalize_log1p(source='counts').find_clusters()
reveal_type(obj)
'''


# --- jedi -----------------------------------------------------------------------------

jedi = pytest.importorskip('jedi')
# One cache per process: parallel workers sharing jedi's pickle cache read partial files.
jedi.settings.cache_directory = tempfile.mkdtemp(prefix='jedi-cache-')
PROJECT = jedi.Project(ROOT, sys_path=[str(ROOT)])


def _complete(code):
    lines = code.splitlines()
    return {c.name for c in jedi.Script(code, project=PROJECT).complete(len(lines), len(lines[-1]))}


def _signatures(code):
    lines = code.splitlines()
    return jedi.Script(code, project=PROJECT).get_signatures(len(lines), len(lines[-1]))


def test_jedi_completes_every_top_level_export():
    assert set(sctidy._LAZY_EXPORTS) <= _complete('import sctidy as st\nst.')


@pytest.mark.parametrize('module', sorted({m for m, _, _ in FUNCTIONS}))
def test_jedi_signatures_match_runtime(module):
    wrong = []
    for _, name, function in (f for f in FUNCTIONS if f[0] == module):
        parameters = inspect.signature(function).parameters.values()
        runtime = [p.name for p in parameters]
        found = _signatures(f'from sctidy.{module} import {name}\n{name}(')
        static = [[p.name for p in s.params] for s in found]
        if any(p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in parameters):
            # jedi replaces forwarded *args/**kwargs by the parameters of the callee.
            named = [p.name for p in parameters if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
            if len(static) != 1 or [n for n in static[0] if n in named] != named:
                wrong.append(f'{name}: {static} lacks {named}')
        elif static != [runtime]:
            wrong.append(f'{name}: {static} != {runtime}')
    assert not wrong, '\n'.join(wrong)


def test_jedi_completes_methods_on_results():
    code = SESSION.replace('reveal_type(obj)', 'obj.find_cl')
    assert 'find_clusters' in _complete(code)


# --- pyright --------------------------------------------------------------------------

PYRIGHT = shutil.which('pyright', path=str(Path(sys.executable).parent)) or shutil.which('pyright')


@pytest.fixture(scope='module')
def pyright(tmp_path_factory):
    if PYRIGHT is None:
        pytest.skip('pyright is not installed')
    directory = tmp_path_factory.mktemp('pyright')

    def run(source):
        (directory / 'probe.py').write_text(source)
        (directory / 'pyrightconfig.json').write_text(json.dumps({
            'pythonVersion': f'{sys.version_info.major}.{sys.version_info.minor}',
            'extraPaths': [str(ROOT)], 'include': ['probe.py'], 'typeCheckingMode': 'basic'}))
        done = subprocess.run([PYRIGHT, '--outputjson', '--pythonpath', sys.executable],
                              cwd=directory, capture_output=True, text=True, timeout=900)
        try:
            return json.loads(done.stdout)['generalDiagnostics']
        except (ValueError, KeyError):
            pytest.skip(f'pyright did not run: {done.stderr[-500:]}')
    return run


def test_pyright_results_are_not_typed_as_anndata(pyright):
    # Calls from user code return a sctidy_object for a sctidy_object (or AnnData) input;
    # a result typed as AnnData makes valid method calls on it errors in the editor.
    imports = [f'from sctidy.{m} import {n} as f{i}' for i, (m, n, _) in enumerate(FUNCTIONS)]
    reveals = [f'reveal_type(f{i})' for i in range(len(FUNCTIONS))]
    diagnostics = pyright('\n'.join(imports + reveals) + '\n')
    wrong = []
    for item in diagnostics:
        if item['severity'] != 'information':
            continue
        index = item['range']['start']['line'] - len(FUNCTIONS)
        result = item['message'].rsplit('->', 1)[-1]
        if 'AnnData' in result:
            wrong.append(f'{FUNCTIONS[index][1]} -> {result.strip()}')
    assert not wrong, '\n'.join(wrong)


def test_pyright_accepts_a_typical_session(pyright):
    diagnostics = pyright(SESSION)
    errors = [f"{d['range']['start']['line']}: {d['message']}" for d in diagnostics
              if d['severity'] == 'error']
    assert not errors, '\n'.join(errors)
    revealed = [d['message'] for d in diagnostics if d['severity'] == 'information']
    assert revealed == ['Type of "obj" is "sctidy_object"']
