"""Token-aware, stdlib-only compiler for the >>> pipeline syntax."""
from __future__ import annotations

import ast
import bisect
import io
import linecache
import os
import sys
import tokenize
import types


class _Compiler(ast.NodeTransformer):
    def __init__(self, source, filename, markers, names):
        self.source = source
        self.lines = io.StringIO(source).readlines()
        self.filename = filename
        self.markers = markers
        self.used = set()
        self.names = names
        self.serial = 0
        self.in_class = 0

    def error(self, message, node):
        line = self.lines[node.lineno - 1] if self.lines else ''
        # AST columns are UTF-8 bytes; SyntaxError columns are characters.
        col = len(line.encode('utf-8')[:node.col_offset].decode('utf-8')) + 1
        raise SyntaxError(message, (self.filename, node.lineno, col, line))

    def marker(self, node):
        if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.RShift):
            return None
        start = (node.left.end_lineno, node.left.end_col_offset)
        end = (node.right.lineno, node.right.col_offset)
        i = bisect.bisect_left(self.markers, start)
        if i < len(self.markers) and self.markers[i] < end:
            return self.markers[i]
        return None

    def free_underscore(self, node, bound=False):
        """Find reserved argument placeholders, respecting lexical bindings."""
        if isinstance(node, ast.Name):
            return node.id == '_' and not bound
        if isinstance(node, ast.Lambda):
            args = node.args
            defaults = args.defaults + [x for x in args.kw_defaults if x is not None]
            params = args.posonlyargs + args.args + args.kwonlyargs
            params += [x for x in (args.vararg, args.kwarg) if x is not None]
            return (any(self.free_underscore(x, bound) for x in defaults)
                    or self.free_underscore(node.body, bound or any(x.arg == '_' for x in params)))
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            for gen in node.generators:
                if self.free_underscore(gen.iter, bound):
                    return True
                bound = bound or any(isinstance(x, ast.Name) and x.id == '_'
                                     for x in ast.walk(gen.target))
                if any(self.free_underscore(x, bound) for x in gen.ifs):
                    return True
            values = [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
            return any(self.free_underscore(x, bound) for x in values)
        if self.marker(node) is not None and isinstance(node.right, ast.Call):
            # A nested pipeline owns its own direct argument placeholders.
            call = node.right
            children = [node.left, call.func]
            children += [x for x in call.args if not isinstance(x, ast.Name) or x.id != '_']
            children += [x.value for x in call.keywords
                         if not isinstance(x.value, ast.Name) or x.value.id != '_']
            return any(self.free_underscore(x, bound) for x in children)
        return any(self.free_underscore(x, bound) for x in ast.iter_child_nodes(node))

    def validate_stage(self, call):
        if not isinstance(call, ast.Call):
            self.error('pipeline RHS must be a function call with parentheses', call)
        if self.in_class:
            self.error('pipelines inside class definitions are not supported', call)
        for node in ast.walk(call):
            if isinstance(node, (ast.Await, ast.Yield, ast.YieldFrom, ast.NamedExpr)):
                self.error('await, yield and assignment expressions are unsupported in pipeline RHS', node)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in {'locals', 'vars', 'eval', 'exec', 'super'}:
                    self.error('scope-sensitive calls are unsupported in pipeline RHS', node)
        if self.free_underscore(call.func):
            self.error('nested _ placeholder in callable lookup is unsupported', call.func)
        values = list(call.args) + [x.value for x in call.keywords]
        for kw in call.keywords:
            if kw.arg is None and self.free_underscore(kw.value):
                self.error('nested _ placeholder in ** expansion is unsupported', kw.value)
        direct = [x for x in values if isinstance(x, ast.Name) and x.id == '_']
        if len(direct) > 1:
            self.error('only one direct _ placeholder is allowed', call)
        for value in values:
            if value not in direct and self.free_underscore(value):
                self.error('nested _ placeholder is unsupported; use one direct argument', value)
        return bool(direct)

    def visit_ClassDef(self, node):
        self.in_class += 1
        try:
            return self.generic_visit(node)
        finally:
            self.in_class -= 1

    def visit_BinOp(self, node):
        marker = self.marker(node)
        if marker is None:
            return self.generic_visit(node)
        self.used.add(marker)
        placeholder = self.validate_stage(node.right)
        left = self.visit(node.left)
        call = self.visit(node.right)
        while True:
            name = '_pipeline_value_' + str(self.serial)
            self.serial += 1
            if name not in self.names:
                self.names.add(name)
                break
        def value(old):
            return ast.copy_location(ast.Name(id=name, ctx=ast.Load()), old)
        if placeholder:
            call.args = [value(x) if isinstance(x, ast.Name) and x.id == '_' else x
                         for x in call.args]
            for kw in call.keywords:
                if isinstance(kw.value, ast.Name) and kw.value.id == '_':
                    kw.value = value(kw.value)
        else:
            call.args.insert(0, value(node.left))
        # The outer call evaluates left before entering the lambda body, hence
        # before even looking up the downstream callable or evaluating its args.
        args = ast.arguments(posonlyargs=[], args=[ast.arg(arg=name)],
                             vararg=None, kwonlyargs=[], kw_defaults=[],
                             kwarg=None, defaults=[])
        lam = ast.copy_location(ast.Lambda(args=args, body=call), node)
        return ast.copy_location(ast.Call(func=lam, args=[left], keywords=[]), node)


def _lex(source, filename):
    lines = io.StringIO(source).readlines()
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line))
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except tokenize.TokenError as exc:
        message, (row, col) = exc.args
        raise SyntaxError(message, (filename, row, col + 1,
                                    lines[row - 1] if row <= len(lines) else '')) from None
    edits, markers = [], []
    names = {t.string for t in tokens if t.type == tokenize.NAME}
    brackets = []
    fstring_depth = 0
    i = 0
    while i < len(tokens):
        a = tokens[i]
        b = tokens[i + 1] if i + 1 < len(tokens) else None
        if (b is not None and a.type == b.type == tokenize.OP and a.string == '>>'
                and b.string == '>' and a.end == b.start):
            row, col = a.start
            edits.append(starts[row - 1] + col)
            markers.append((row, len(lines[row - 1][:col].encode('utf-8'))))
            for frame in brackets:
                frame[1] = True
            i += 2
            continue
        if a.type == tokenize.FSTRING_START:
            fstring_depth += 1
        elif a.type == tokenize.FSTRING_END:
            fstring_depth -= 1
        elif a.type == tokenize.OP:
            if a.string in ('(', '[', '{'):
                brackets.append([a.string, False])
            elif a.string in (')', ']', '}'):
                if brackets:
                    brackets.pop()
            elif (a.string == '=' and fstring_depth and brackets
                  and brackets[-1] == ['{', True]):
                row, col = a.start
                raise SyntaxError('pipeline in f-string debug expression is unsupported; use a normal field',
                                  (filename, row, col + 1, lines[row - 1]))
        i += 1
    chars = list(source)
    for offset in edits:
        chars[offset + 2] = ' '
    return ''.join(chars), markers, names


def compile_pipeline(source: str, filename='<pipeline>') -> types.CodeType:
    """Compile trusted Python with >>>; do not execute it.

    Parameters
    ----------
    source : required
        Source code string.
    filename : default '<pipeline>'
        File name used in the code object and in ``SyntaxError`` messages.

    Returns
    -------
    ``types.CodeType`` compiled in ``'exec'`` mode.

    Examples
    --------
    >>> from sctidy.core.pipeline import compile_pipeline
    >>> code = compile_pipeline(open('analysis.pyp').read(), filename='analysis.pyp')
    """
    if not isinstance(source, str):
        raise TypeError('source must be str')
    rewritten, markers, names = _lex(source, filename)
    try:
        tree = ast.parse(rewritten, filename=filename)
    except SyntaxError as exc:
        original_lines = io.StringIO(source).readlines()
        if exc.lineno and exc.lineno <= len(original_lines):
            exc.text = original_lines[exc.lineno - 1]
        raise
    if markers:
        # Python normalizes identifiers (NFKC); token spellings alone are not
        # sufficient to avoid collisions with generated ASCII parameter names.
        names.update(node.id for node in ast.walk(tree) if isinstance(node, ast.Name))
        names.update(node.arg for node in ast.walk(tree) if isinstance(node, ast.arg))
        transformer = _Compiler(source, filename, markers, names)
        tree = transformer.visit(tree)
        if transformer.used != set(markers):
            row, byte_col = next(x for x in markers if x not in transformer.used)
            line = io.StringIO(source).readlines()[row - 1]
            col = len(line.encode('utf-8')[:byte_col].decode('utf-8')) + 1
            raise SyntaxError('unsupported pipeline syntax', (filename, row, col, line))
        ast.fix_missing_locations(tree)
    try:
        return compile(tree, filename, 'exec', dont_inherit=True)
    except SyntaxError as exc:
        if exc.lineno and exc.lineno <= len(io.StringIO(source).readlines()):
            exc.text = io.StringIO(source).readlines()[exc.lineno - 1]
        raise


def exec_pipeline(source, namespace=None, filename='<pipeline>'):
    """Execute trusted source; preserve and return a supplied namespace dict.

    Parameters
    ----------
    source : required
        Source code string.
    namespace : default None
        Globals ``dict`` to execute in (preserved and returned); ``None`` creates a new empty dict.
    filename : default '<pipeline>'
        File name for tracebacks and error messages.

    Returns
    -------
    the namespace ``dict`` after execution.

    Examples
    --------
    >>> from sctidy.core.pipeline import exec_pipeline
    >>> namespace = exec_pipeline(open('analysis.pyp').read(), {'obj': obj}, filename='analysis.pyp')
    """
    if namespace is None:
        namespace = {}
    linecache.cache[filename] = (len(source), None, io.StringIO(source).readlines(), filename)
    code = compile_pipeline(source, filename)
    exec(code, namespace)
    return namespace


def main():
    """Command-line entry point: ``python pipeline.py SCRIPT.pyp [arguments ...]`` runs the script as
    ``__main__`` with ``exec_pipeline``, with ``sys.argv`` shifted to the script and its arguments
    and ``sys.path[0]`` set to the script directory.

    No parameters.

    Returns
    -------
    ``int`` exit status: ``0`` on success, ``2`` for missing arguments or an unreadable script.

    Examples
    --------
    >>> from sctidy.core.pipeline import main
    >>> status = main()
    """
    if len(sys.argv) < 2:
        print('Usage: python pipeline.py SCRIPT.pyp [arguments ...]', file=sys.stderr)
        return 2
    script = sys.argv[1]
    path = os.path.abspath(script)
    try:
        with tokenize.open(path) as stream:
            source = stream.read()
    except OSError as exc:
        print(f'pipeline.py: {exc}', file=sys.stderr)
        return 2
    sys.argv = sys.argv[1:]
    sys.path[0] = os.path.dirname(path)
    module = types.ModuleType('__main__')
    module.__dict__.update(__file__=path, __package__=None, __spec__=None, __cached__=None)
    sys.modules['__main__'] = module
    exec_pipeline(source, module.__dict__, path)
    return 0


if __name__ == '__main__':
    sys.exit(main())
