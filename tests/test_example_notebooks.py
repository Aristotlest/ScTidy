"""Example and validation notebooks call scTidy functions only with keywords their current signatures accept.

Most notebooks are not executed by the suite, so a renamed parameter (0.5.0 replaced
``method=``/``flavor=`` with ``route=``) would otherwise leave them failing silently.
"""
import ast
import importlib
import inspect
import json
from pathlib import Path

import nbformat
import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted([*ROOT.glob('examples/*.ipynb'), *ROOT.glob('notebooks/*.ipynb')])


def _public_functions():
    manifest = json.loads((ROOT / 'docs/api_manifest.json').read_text())
    functions = {}
    for module, entry in manifest.items():
        if any(part.startswith('_') for part in module.split('.')):
            continue
        loaded = importlib.import_module('sctidy.' + module)
        for name in entry['public']:
            value = getattr(loaded, name, None)
            if callable(value) and not inspect.isclass(value):
                functions[(module, name)] = value
    return functions


FUNCTIONS = _public_functions()


def _cell_tree(source):
    # The >>> pipe and IPython magics are not Python; blank them before parsing.
    lines = [line for line in source.replace('>>>', ' | ').splitlines()
             if not line.lstrip().startswith(('%', '!'))]
    return ast.parse('\n'.join(lines))


def _targets(tree, scope):
    """Record names and module aliases bound by imports from sctidy (scope is shared across cells)."""
    import sctidy
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == 'sctidy' or alias.name.startswith('sctidy.'):
                    scope[alias.asname or alias.name] = alias.name
        elif isinstance(node, ast.ImportFrom) and (node.module or '').split('.')[0] == 'sctidy':
            for alias in node.names:
                if node.module == 'sctidy':
                    value = getattr(sctidy, alias.name)
                    scope[alias.asname or alias.name] = value if callable(value) else 'sctidy.' + alias.name
                else:
                    scope[alias.asname or alias.name] = getattr(importlib.import_module(node.module), alias.name)


def _resolve(func, scope):
    if isinstance(func, ast.Name):
        value = scope.get(func.id)
        return value if callable(value) else None
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        module = scope.get(func.value.id)
        if isinstance(module, str):
            return getattr(importlib.import_module(module), func.attr, None)
    return None


def _object_methods():
    from sctidy import sctidy_object
    import anndata
    import pandas as pd
    # Method calls on objects are checked only for names pandas/AnnData do not also define.
    foreign = set(dir(pd.DataFrame)) | set(dir(anndata.AnnData)) | set(dir(pd.Series))
    return {name: getattr(sctidy_object, name) for name in dir(sctidy_object)
            if not name.startswith('_') and name not in foreign and callable(getattr(sctidy_object, name))}


def _unknown_keywords(function, keywords):
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        return []
    if any(p.kind is p.VAR_KEYWORD for p in signature.parameters.values()):
        return []
    return [k for k in keywords if k not in signature.parameters]


def test_every_example_notebook_is_checked():
    assert len(NOTEBOOKS) >= 30
    assert len(FUNCTIONS) > 300


@pytest.mark.parametrize('path', NOTEBOOKS, ids=lambda p: f'{p.parent.name}/{p.stem}')
def test_notebook_calls_use_current_keywords(path):
    methods = _object_methods()
    scope, problems, checked = {}, [], 0
    for cell in nbformat.read(path, as_version=4).cells:
        if cell.cell_type != 'code':
            continue
        tree = _cell_tree(cell.source)
        _targets(tree, scope)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            function = _resolve(node.func, scope)
            if function is None and isinstance(node.func, ast.Attribute):
                function = methods.get(node.func.attr)
            if function is None:
                continue
            checked += 1
            keywords = [k.arg for k in node.keywords if k.arg is not None]
            for keyword in _unknown_keywords(function, keywords):
                problems.append(f'cell {cell.get("id")}: {getattr(function, "__name__", function)}({keyword}=...)')
    assert not problems, '\n'.join(problems)
    assert checked, f'{path.name}: no scTidy call found'
