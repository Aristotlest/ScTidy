"""docs/api_manifest.json and docs/FUNCTIONS.md stay in sync with the source.

The manifest is regenerated with ``scripts/source_inventory.py --output
docs/api_manifest.json``; FUNCTIONS.md is maintained by hand, so its entries
(``### `sctidy.<module>``` / ``#### `<name>``` followed by a ``python`` block)
are checked against the live AST inventory.
"""
import ast
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOT_DEFINITIONS = {('core.verbs', 'col')}      # module-level object, documented without a signature


@pytest.fixture(scope='module')
def current():
    from scripts.source_inventory import inventory
    return inventory()


def _documented():
    """{(module, name): code block} for every FUNCTIONS.md entry."""
    entries, module, name = {}, None, None
    lines = (ROOT / 'docs/FUNCTIONS.md').read_text().split('\n')
    i = 0
    while i < len(lines):
        line = lines[i]
        heading = re.match(r'^### `sctidy\.([\w.]+)`', line)
        if heading:
            module, name = heading.group(1), None
        heading = re.match(r'^#### `([\w.]+)`', line)
        if heading:
            name = heading.group(1)
        if line.startswith('```python') and module and name:
            end = next(j for j in range(i + 1, len(lines)) if lines[j].startswith('```'))
            assert (module, name) not in entries, f'duplicate FUNCTIONS.md entry {module}.{name}'
            entries[(module, name)] = '\n'.join(lines[i + 1:end])
            name, i = None, end
        i += 1
    return entries


def _public(current):
    return {(module, name): value for module, record in current.items() if not any(part.startswith('_') for part in module.split('.'))
            for name, value in record.get('public', {}).items()}


def _arguments(source):
    return ast.dump(ast.parse(source).body[0].args)


def test_manifest_matches_source(current):
    manifest = json.loads((ROOT / 'docs/api_manifest.json').read_text())
    stale = sorted(module for module in set(current) | set(manifest) if current.get(module) != manifest.get(module))
    assert not stale, f'regenerate docs/api_manifest.json (scripts/source_inventory.py); differs for {stale}'


def test_functions_doc_lists_every_public_definition(current):
    documented = set(_documented()) - NOT_DEFINITIONS
    public = set(_public(current))
    assert not public - documented, f'missing from FUNCTIONS.md: {sorted(public - documented)}'
    assert not documented - public, f'documented but not public: {sorted(documented - public)}'


def test_functions_doc_signatures_match_source(current):
    public = _public(current)
    wrong = []
    for key, block in _documented().items():
        signature = public.get(key)
        if not isinstance(signature, str):       # classes and module-level objects
            continue
        module, name = key
        try:
            documented = _arguments('def ' + ' '.join(block.split()) + ': pass')
        except SyntaxError:
            wrong.append(f'{module}.{name}: code block is not a signature')
            continue
        if documented != _arguments(f'def {name}({signature}): pass'):
            wrong.append(f'{module}.{name}: source has ({signature})')
    assert not wrong, 'FUNCTIONS.md signatures differ from the source:\n' + '\n'.join(wrong)


def test_every_public_definition_has_one_valid_example():
    """One ``**Example:**`` per entry: it imports and calls the target with real parameter names."""
    from scripts import docstring_sync
    problems = docstring_sync.check_examples()
    assert not problems, 'FUNCTIONS.md examples:\n' + '\n'.join(problems)


def test_parameter_table_defaults_match_source():
    """Every parameter row's Default column equals the signature default (or ``—`` if required)."""
    from scripts import docstring_sync as ds
    entries = ds.parse_functions_md()
    wrong = []
    for key, module, path in ds.public_definitions():
        node = ds._find(ast.parse((ds.PACKAGE / f"{module.replace('.', '/')}.py").read_text()), path)
        if isinstance(node, ast.ClassDef):
            node = ds._class_init(node)
            if node is None:
                continue
        a = node.args
        pos = a.posonlyargs + a.args
        defaults = [None] * (len(pos) - len(a.defaults)) + list(a.defaults)
        for arg, default in list(zip(pos, defaults)) + list(zip(a.kwonlyargs, a.kw_defaults)):
            row = entries[key]['params'].get(arg.arg)
            if row is None:                    # self/cls, or inherited from the delegate entry
                continue
            text = row[0].strip().strip('`').strip()
            if default is None:
                ok = text in ('—', '-', '')
            else:
                try:
                    ok = ast.unparse(ast.parse(text, mode='eval')) == ast.unparse(default)
                except SyntaxError:
                    ok = False
            if not ok:
                wrong.append(f'{key}.{arg.arg}: table {row[0]!r}, source '
                             f'{"required" if default is None else ast.unparse(default)}')
    assert not wrong, 'FUNCTIONS.md defaults differ from the source:\n' + '\n'.join(wrong)


def test_source_docstrings_in_sync_with_functions_doc():
    """Source docstrings are generated from FUNCTIONS.md (``scripts/docstring_sync.py --write``)."""
    from scripts import docstring_sync
    changed = docstring_sync.run(write=False)
    assert not changed, ('run `python scripts/docstring_sync.py --write`; out of sync:\n'
                         + '\n'.join(changed))
