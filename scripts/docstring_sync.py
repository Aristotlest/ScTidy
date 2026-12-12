"""Generate the Parameters / Returns / Examples sections of public docstrings from docs/FUNCTIONS.md.

docs/FUNCTIONS.md is the single source: each public entry (``#### `name``` for functions and classes,
``##### `Class.method``` for public methods) carries a parameter table, a ``**Returns:**`` line and one
``**Example:**`` block.  This script writes them into the source docstrings (numpydoc layout) and can
check that the source is in sync:

    python -B scripts/docstring_sync.py --check   # exit 1 and list the definitions that differ
    python -B scripts/docstring_sync.py --write   # rewrite the docstrings in sctidy/

The prose of an existing docstring (everything before its first section header) is kept verbatim.
Definitions in MERGE already carried hand-written numpydoc sections before this script existed; for
them existing sections are kept and only missing parameters, a missing Returns and a missing Examples
section are added.  Method entries may name a delegate (``Delegates to `sctidy.<module>.<function>`.``);
parameters without a description of their own take the delegate's description.
No scientific module is imported; everything is read from the AST and the Markdown text.
"""
import argparse
import ast
import json
import re
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / 'sctidy'
FUNCTIONS_MD = ROOT / 'docs' / 'FUNCTIONS.md'
MANIFEST = ROOT / 'docs' / 'api_manifest.json'
WIDTH = 99

# Docstrings that already had hand-written numpydoc sections (2026-12-02); existing sections are kept.
MERGE = frozenset({
    'trajectory.ddrtree.ddrtree', 'pp.dimensionality.run_diffusion_map', 'stats.fgsea_gsea.fgsea_multilevel',
    'stats.fgsea_gsea.run_fgsea_gsea', 'annotation.annotated_heatmap.plot_annotated_heatmap',
    'annotation.aucell_thresholds.explore_aucell_thresholds', 'pp.cell_cycle.add_module_score', 'annotation.cnv.run_infercnv',
    'stats.milo.build_milo_nhoods', 'stats.milo.run_milo_da', 'stats.milo.annotate_milo_nhoods',
    'stats.milo.annotate_milo_nhoods_continuous', 'stats.sample_density.normalize_chi_squared',
    'stats.sample_density.sketch_data', 'stats.sample_density.sketch_data_by_group', 'stats.sample_density.quick_cor_test',
    'stats.sample_density.run_pls', 'stats.sample_density.project_cell_embeddings', 'stats.sample_density.find_sm_nn',
    'stats.sample_density.find_mm_nn', 'stats.sample_density.generate_sample_object',
    'stats.sample_density.prepare_sample_object', 'trajectory.slingshot.run_slingshot',
    'pp.snn_graph.run_seurat_umap', 'spatial.banksy.build_banksy_matrix',
    'trajectory.differential_expression.run_trajectory_de', 'pp.ucell_scoring.add_ucell_score',
})
SECTION = re.compile(r'^[ \t]*(Parameters|Other Parameters|Returns|Yields|Raises|Warns|Attributes|Examples|Notes|'
                     r'See Also|References)[ \t]*\n[ \t]*-{3,}[ \t]*$', re.M)
DELEGATE = re.compile(r'^Delegates to `sctidy\.([\w.]+)\.(\w+)`')


# ----------------------------------------------------------------------------------------------- FUNCTIONS.md
def _cells(row):
    """Split a Markdown table row on pipes outside backtick spans (``\\|`` is a literal pipe)."""
    cells, cur, tick = [], '', False
    body = row.strip()[1:-1] if row.strip().endswith('|') else row.strip()[1:]
    i = 0
    while i < len(body):
        ch = body[i]
        if ch == '\\' and body[i + 1:i + 2] == '|':
            cur += '|'; i += 2; continue
        if ch == '`':
            tick = not tick
        if ch == '|' and not tick:
            cells.append(cur.strip()); cur = ''
        else:
            cur += ch
        i += 1
    cells.append(cur.strip())
    return cells


def parse_functions_md(text=None):
    """{'module.name' or 'module.Class.method': entry dict} for every FUNCTIONS.md entry."""
    lines = (text if text is not None else FUNCTIONS_MD.read_text()).split('\n')
    entries, module, key, start = {}, None, None, None

    def close(end):
        if key is not None:
            entries[key] = _entry(lines[start:end])
    for i, line in enumerate(lines):
        m3 = re.match(r'^### `sctidy\.([\w.]+)`', line)
        m4 = re.match(r'^#### `([\w.]+)`', line)
        m5 = re.match(r'^##### `(\w+)\.(\w+)`', line)
        if line.startswith('#'):
            close(i)
            key = None
        if m3:
            module = m3.group(1)
        elif m4 and module:
            key, start = f'{module}.{m4.group(1)}', i + 1
        elif m5 and module:
            key, start = f'{module}.{m5.group(1)}.{m5.group(2)}', i + 1
    close(len(lines))
    return entries


def _entry(block):
    entry = {'signature': None, 'prose': [], 'params': {}, 'param_order': [], 'returns': None,
             'example': None, 'delegate': None}
    i, para, in_example = 0, [], False

    def flush():
        if para:
            entry['prose'].append(' '.join(para)); para.clear()
    while i < len(block):
        line = block[i]
        if line.startswith('```'):
            flush()
            end = next(j for j in range(i + 1, len(block)) if block[j].startswith('```'))
            code = '\n'.join(block[i + 1:end])
            if in_example:
                entry['example'] = code; in_example = False
            elif entry['signature'] is None and line.startswith('```python'):
                entry['signature'] = ' '.join(code.split())
            else:
                entry['prose'].append('```' + code + '```')
            i = end + 1; continue
        if line.startswith('| Parameter |'):
            flush()
            i += 2
            while i < len(block) and block[i].startswith('|'):
                c = _cells(block[i])
                name = c[0].strip('`')
                entry['params'][name] = (c[1], c[2]); entry['param_order'].append(name)
                i += 1
            continue
        if line.startswith('**Returns:**'):
            flush()
            ret = [line[len('**Returns:**'):].strip()]
            i += 1
            while i < len(block) and block[i].strip():
                ret.append(block[i].strip()); i += 1
            entry['returns'] = ' '.join(ret)
            continue
        if line.strip() == '**Example:**':
            flush(); in_example = True; i += 1; continue
        m = DELEGATE.match(line)
        if m:
            entry['delegate'] = f'{m.group(1)}.{m.group(2)}'
        if not line.strip():
            flush()
        elif line.lstrip().startswith(('- ', '* ')):
            flush(); para.append(line.strip())
        else:
            para.append(line.strip())
        i += 1
    flush()
    return entry


# ------------------------------------------------------------------------------------------------- rendering
def _rst(text):
    """Markdown inline -> reST: `x` -> ``x``, [a](b) -> a, **b** kept."""
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)
    return re.sub(r'(?<!`)`([^`\n]+)`(?!`)', r'``\1``', text)


def _wrap(text, indent):
    return textwrap.fill(_rst(text), width=WIDTH - len(indent), break_long_words=False,
                         break_on_hyphens=False).split('\n')


def _signature_params(node):
    a = node.args
    out = []
    pos = a.posonlyargs + a.args
    defaults = [None] * (len(pos) - len(a.defaults)) + list(a.defaults)
    for p, d in zip(pos, defaults):
        out.append((p.arg, d is not None))
    if a.vararg:
        out.append(('*' + a.vararg.arg, True))
    for p, d in zip(a.kwonlyargs, a.kw_defaults):
        out.append((p.arg, d is not None))
    if a.kwarg:
        out.append(('**' + a.kwarg.arg, True))
    return [(n, has) for n, has in out if n not in ('self', 'cls')]


def describe(key, entries, node):
    """[(name, header, description)] for every signature parameter of a definition."""
    entry = entries[key]
    deleg = entries.get(entry['delegate']) if entry['delegate'] else None
    out = []
    for name, has_default in _signature_params(node):
        src = entry['params'].get(name) or (deleg['params'].get(name) if deleg else None)
        if src is None:
            raise KeyError(f'{key}: no description for parameter {name!r} (FUNCTIONS.md table or delegate)')
        default, desc = src
        default = default.strip()
        if name.startswith('*'):
            header = name
        elif default in ('—', '-', '') or not has_default:
            header = f'{name} : required'
        else:
            header = f'{name} : default {default.strip("`")}'
        out.append((name, header, desc))
    return out


def _example_lines(code, indent):
    tree = ast.parse(code)
    src = code.split('\n')
    out, done = [], 0
    for stmt in tree.body:
        first, last = stmt.lineno - 1, stmt.end_lineno - 1
        for k in range(done, first):      # comment lines between statements
            if src[k].strip():
                out.append(indent + '>>> ' + src[k].strip())
        for k in range(first, last + 1):
            out.append(indent + ('>>> ' if k == first else '... ') + src[k])
        done = last + 1
    return out


def _params_block(params, indent):
    out = []
    for _, header, desc in params:
        out.append(indent + header)
        out += [indent + '    ' + x for x in _wrap(desc, indent + '    ')]
    return out


def _section(title, body, indent):
    return [indent + title, indent + '-' * len(title)] + body


def render(key, entries, node, raw_inner, indent):
    """New inner docstring text (without the quotes) for one definition."""
    entry = entries[key]
    deleg = entries.get(entry['delegate']) if entry['delegate'] else None
    params = describe(key, entries, node)
    returns = entry['returns'] or (deleg['returns'] if deleg else None)
    if entry['example'] is None:
        raise KeyError(f'{key}: FUNCTIONS.md entry has no **Example:** block')
    example = _example_lines(entry['example'], indent)
    if raw_inner is None or not raw_inner.strip():
        prose = [p for p in entry['prose'] if not DELEGATE.match(p)]
        if deleg and not prose:
            prose = deleg['prose'][:1]
        summary = []
        for k, p in enumerate(prose or [key.rsplit('.', 1)[-1]]):
            if k:
                summary.append('')
            if p.startswith('```'):
                summary += [indent + x for x in p.strip('`').split('\n')]
            else:
                summary += [indent + x for x in _wrap(p, indent)]
        if entry['delegate']:
            summary += ['', indent + f'Method form of ``sctidy.{entry["delegate"]}`` applied to this object.']
        summary[0] = summary[0][len(indent):]
        raw_inner = '\n'.join(summary)
    qual = key.split('.', 1)[1]
    module = key.split('.', 1)[0]
    if f'{module}.{qual}' in MERGE:
        return _merge(raw_inner, params, returns, example, indent)
    m = SECTION.search(raw_inner)
    prose = (raw_inner[:m.start()] if m else raw_inner).rstrip()
    blocks = []
    if params:
        blocks.append(_section('Parameters', _params_block(params, indent), indent))
    if returns:
        blocks.append(_section('Returns', [indent + x for x in _wrap(returns, indent)], indent))
    blocks.append(_section('Examples', example, indent))
    body = [prose] + ['\n'.join(b) for b in blocks]
    return '\n\n'.join(body) + '\n' + indent


def _merge(raw_inner, params, returns, example, indent):
    text = raw_inner.rstrip()
    heads = [(m.group(1), m.start(), m.end()) for m in SECTION.finditer(text)]
    names = {h for h, _, _ in heads}

    def section_span(title):
        for k, (h, s, e) in enumerate(heads):
            if h == title:
                return s, e, (heads[k + 1][1] if k + 1 < len(heads) else len(text))
        return None
    if 'Parameters' in names:
        s, e, end = section_span('Parameters')
        body = text[e:end]
        present = set()
        for ln in body.split('\n'):
            if ln.startswith(indent) and not ln.startswith(indent + ' ') and ln.strip():
                head = ln.strip().split(' :')[0]
                present |= {x.strip().lstrip('*') for x in head.split(',')}
        missing = [p for p in params if p[0].lstrip('*') not in present]
        if missing:
            add = '\n'.join(_params_block(missing, indent))
            text = text[:end].rstrip() + '\n' + add + ('\n\n' + text[end:].lstrip('\n') if end < len(text) else '')
    elif params:
        block = '\n'.join(_section('Parameters', _params_block(params, indent), indent))
        if heads:
            s = heads[0][1]
            text = text[:s].rstrip() + '\n\n' + block + '\n\n' + text[s:]
        else:
            text = text + '\n\n' + block
    heads = [(m.group(1), m.start(), m.end()) for m in SECTION.finditer(text)]
    names = {h for h, _, _ in heads}
    if 'Returns' not in names and returns:
        block = '\n'.join(_section('Returns', [indent + x for x in _wrap(returns, indent)], indent))
        after = [s for h, s, _ in heads if h not in ('Parameters', 'Other Parameters')]
        pos = min(after) if after else len(text)
        text = text[:pos].rstrip() + '\n\n' + block + ('\n\n' + text[pos:] if pos < len(text) else '')
    if 'Examples' not in names:
        text = text.rstrip() + '\n\n' + '\n'.join(_section('Examples', example, indent))
    return text.rstrip() + '\n' + indent


# ---------------------------------------------------------------------------------------------- source edits
def public_definitions():
    """[(key, module, node path)] for every public function, class and class method of the manifest."""
    manifest = json.loads(MANIFEST.read_text())
    out = []
    for module, record in manifest.items():
        if any(part.startswith('_') for part in module.split('.')):
            continue
        for name, value in record.get('public', {}).items():
            out.append((f'{module}.{name}', module, (name,)))
            if isinstance(value, dict):
                for meth in value.get('methods', {}):
                    out.append((f'{module}.{name}.{meth}', module, (name, meth)))
    return out


def _find(tree, path):
    node = tree
    for part in path:
        node = next(n for n in node.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == part)
    return node


def _class_init(node):
    """Constructor node of a class (its __init__), or None (NamedTuple, warnings, ...)."""
    return next((n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == '__init__'), None)


def process_module(module, keys, entries, write):
    path = PACKAGE / f"{module.replace('.', '/')}.py"
    text = path.read_text()
    tree = ast.parse(text)
    lines = text.split('\n')
    edits, changed = [], []
    for key, dpath in keys:
        node = _find(tree, dpath)
        sig_node = node
        if isinstance(node, ast.ClassDef):
            sig_node = _class_init(node) or ast.parse('def f(): pass').body[0]
        first = node.body[0]
        head = lines[first.lineno - 1][:first.col_offset]
        inline = bool(head.strip())            # one-line definition: `def f(x): return x`
        indent = ' ' * (node.col_offset + 4) if inline else ' ' * first.col_offset
        has_doc = isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) \
            and isinstance(first.value.value, str)
        prefix, raw_inner = '', None
        if has_doc and inline:
            raise ValueError(f'{key}: one-line definition with an inline docstring')
        if has_doc:
            seg = '\n'.join(lines[first.lineno - 1:first.end_lineno])
            seg = seg[first.col_offset:]
            m = re.match(r'^([rRuU]?)("""|\'\'\')(.*)\2\s*$', seg, re.S)
            if not m:
                raise ValueError(f'{key}: unsupported docstring form')
            prefix, raw_inner = m.group(1), m.group(3)
        new_inner = render(key, entries, sig_node, raw_inner, indent)
        gen_part = new_inner if raw_inner is None else new_inner[len(raw_inner.rstrip()):]
        if '\\' in gen_part and 'r' not in prefix.lower():
            if raw_inner is not None and '\\' in raw_inner:
                raise ValueError(f'{key}: backslash in generated text and non-raw docstring with escapes')
            prefix = 'r'
        new_doc = indent + prefix + '"""' + new_inner + '"""'
        if raw_inner is not None and new_inner == raw_inner and prefix == (re.match(r'^[rRuU]?', seg).group(0)):
            continue
        changed.append(key)
        if has_doc:
            edits.append((first.lineno - 1, first.end_lineno, new_doc.split('\n')))
        elif inline:
            row = lines[first.lineno - 1]
            edits.append((first.lineno - 1, first.lineno,
                          [head.rstrip()] + new_doc.split('\n') + [indent + row[first.col_offset:]]))
        else:
            edits.append((first.lineno - 1, first.lineno - 1, new_doc.split('\n')))
    if write and edits:
        for s, e, new in sorted(edits, reverse=True):
            lines[s:e] = new
        out = '\n'.join(lines)
        ast.parse(out)
        path.write_text(out)
    return changed


def run(write):
    entries = parse_functions_md()
    by_module = {}
    for key, module, dpath in public_definitions():
        if key not in entries:
            raise KeyError(f'{key}: no FUNCTIONS.md entry')
        by_module.setdefault(module, []).append((key, dpath))
    changed = []
    for module, keys in by_module.items():
        changed += process_module(module, keys, entries, write)
    return changed


# ---------------------------------------------------------------------------------------------- example check
def check_example(key, code, signature_node, kind):
    """Problems with one example: syntax, the target call, keyword names and required arguments."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f'{key}: example is not valid Python ({exc.msg})']
    module, name = key.rsplit('.', 1)       # module is used for functions and classes only
    problems = []
    if len(tree.body) > 5:
        problems.append(f'{key}: example has {len(tree.body)} statements (keep it to one short call)')
    if kind in ('function', 'class'):
        imported = any(isinstance(n, ast.ImportFrom) and n.module == f'sctidy.{module}'
                       and any(a.name == name and a.asname is None for a in n.names) for n in ast.walk(tree))
        if not imported:
            problems.append(f'{key}: example must import it with `from sctidy.{module} import {name}`')
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and (
        (kind != 'method' and isinstance(n.func, ast.Name) and n.func.id == name)
        or (kind == 'method' and isinstance(n.func, ast.Attribute) and n.func.attr == name))]
    if kind == 'class' and not calls:
        if not any(isinstance(n, ast.Name) and n.id == name for n in ast.walk(tree)) and not problems:
            problems.append(f'{key}: example does not use {name}')
        return problems
    if not calls:
        return problems + [f'{key}: example does not call {name}']
    if signature_node is None:
        return problems
    a = signature_node.args
    pos = [p.arg for p in a.posonlyargs + a.args if p.arg not in ('self', 'cls')]
    n_pos_default = len(a.defaults)
    required_pos = pos[:len(pos) - n_pos_default] if n_pos_default else pos
    posonly = {p.arg for p in a.posonlyargs}
    kwonly = [p.arg for p in a.kwonlyargs]
    required_kw = [p.arg for p, d in zip(a.kwonlyargs, a.kw_defaults) if d is None]
    allowed = (set(pos) - posonly) | set(kwonly)
    call = calls[0]
    given = {k.arg for k in call.keywords if k.arg}
    if any(k.arg is None for k in call.keywords) or any(isinstance(x, ast.Starred) for x in call.args):
        return problems                    # ** or * unpacking: cannot check statically
    if not a.kwarg:
        bad = sorted(given - allowed)
        if bad:
            problems.append(f'{key}: unknown keyword(s) {bad}')
    if len(call.args) > len(pos) and not a.vararg:
        problems.append(f'{key}: {len(call.args)} positional arguments, signature takes {len(pos)}')
    covered = set(pos[:len(call.args)]) | given
    missing = [p for p in required_pos + required_kw if p not in covered]
    if missing:
        problems.append(f'{key}: missing required argument(s) {missing}')
    return problems


def check_examples(entries=None):
    entries = entries if entries is not None else parse_functions_md()
    problems = []
    for key, module, dpath in public_definitions():
        entry = entries.get(key)
        if entry is None:
            problems.append(f'{key}: no FUNCTIONS.md entry'); continue
        if not entry['example']:
            problems.append(f'{key}: no **Example:** block'); continue
        node = _find(ast.parse((PACKAGE / f"{module.replace('.', '/')}.py").read_text()), dpath)
        kind = 'method' if len(dpath) == 2 else ('class' if isinstance(node, ast.ClassDef) else 'function')
        sig = _class_init(node) if kind == 'class' else node
        problems += check_example(key, entry['example'], sig, kind)
    return problems


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--check', action='store_true')
    g.add_argument('--write', action='store_true')
    args = p.parse_args(argv)
    problems = check_examples()
    if problems:
        print('\n'.join(problems)); return 1
    changed = run(write=args.write)
    if args.check and changed:
        print('docstrings out of sync with docs/FUNCTIONS.md:\n' + '\n'.join(changed)); return 1
    print(f'{"rewrote" if args.write else "in sync:"} {len(changed) if args.write else "all"} docstrings')
    return 0


if __name__ == '__main__':
    sys.exit(main())
