"""Opt-in >>> pipeline support for a single IPython InteractiveShell."""
from __future__ import annotations

import ast
import importlib.util
import io
import sys
import tokenize
from pathlib import Path

_STATE = '_sctidy_pipeline_interactive_state'


def _load_compiler():
    """Load the adjacent compiler by path, independent of sys.path ordering."""
    path = Path(__file__).resolve().with_name('pipeline.py')
    existing = sys.modules.get('sctidy.core.pipeline')
    existing_path = getattr(existing, '__file__', None)
    if existing_path is not None and Path(existing_path).resolve() == path:
        return existing
    name = '_sctidy_adjacent_pipeline'
    module = sys.modules.get(name)
    module_path = getattr(module, '__file__', None)
    if module_path is not None and Path(module_path).resolve() == path:
        return module
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'cannot load adjacent pipeline compiler: {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _tokens(source):
    """Return tokens emitted before any incomplete-input tokenizer error."""
    result = []
    generator = tokenize.generate_tokens(io.StringIO(source).readline)
    try:
        while True:
            result.append(next(generator))
    except StopIteration:
        pass
    except (tokenize.TokenError, IndentationError):
        pass
    return result


def _has_pipeline(source):
    tokens = _tokens(source)
    for a, b in zip(tokens, tokens[1:]):
        if (a.type == b.type == tokenize.OP and a.string == '>>'
                and b.string == '>' and a.end == b.start):
            return True
    return False


def _probe_source(source):
    """Replace only lexical pipeline tokens while preserving exact positions."""
    tokens = _tokens(source)
    chars = list(source)
    offsets = [0]
    for line in io.StringIO(source).readlines():
        offsets.append(offsets[-1] + len(line))
    for a, b in zip(tokens, tokens[1:]):
        if (a.type == b.type == tokenize.OP and a.string == '>>'
                and b.string == '>' and a.end == b.start):
            row, col = a.start
            chars[offsets[row - 1] + col + 2] = ' '
    return ''.join(chars)


def _prompt_stripper(transform):
    cls = type(transform)
    if cls.__name__ != 'PromptStripper':
        return False
    if (getattr(transform, 'doctest', False)
            and hasattr(transform, '_doctest_ps1_re')):
        return True  # IPython 9.15 doctest-aware implementation
    # IPython 9.1 has separate Python and In[...] prompt strippers. Guard
    # only the exact Python prompt patterns; leave the In[...] hook intact.
    return (getattr(getattr(transform, 'initial_re', None), 'pattern', None)
            == r'^>>>( |$)'
            and getattr(getattr(transform, 'prompt_re', None), 'pattern', None)
            == r'^(>>>|\.\.\.)( |$)')


def enable_pipeline(shell=None):
    """Enable >>> compilation on one InteractiveShell; importing never enables it.

    Parameters
    ----------
    shell : default None
        IPython ``InteractiveShell``; ``None`` uses ``IPython.get_ipython()``. Raises
        ``RuntimeError`` if no active shell is available.

    Returns
    -------
    ``None``.

    Examples
    --------
    >>> from sctidy.core.pipeline_interactive import enable_pipeline
    >>> enable_pipeline()
    """
    if shell is None:
        try:
            from IPython import get_ipython
            shell = get_ipython()
        except ImportError:
            shell = None
    if shell is None or not hasattr(shell, 'compile'):
        raise RuntimeError('enable_pipeline requires an active IPython InteractiveShell')
    state = getattr(shell, _STATE, None)
    if state is not None:
        return

    compiler = _load_compiler()
    manager = shell.input_transformer_manager
    original_ast_parse = shell.compile.ast_parse
    compiler_had_instance_attr = 'ast_parse' in vars(shell.compile)
    original_check = manager.check_complete
    state = {'enabled': True}

    def ast_parse(source, filename='<unknown>', symbol='exec'):
        if not state['enabled']:
            return original_ast_parse(source, filename, symbol)
        lexed, markers, names = compiler._lex(source, filename)
        try:
            tree = original_ast_parse(lexed, filename, symbol)
        except SyntaxError as exc:
            original_lines = io.StringIO(source).readlines()
            if exc.lineno and exc.lineno <= len(original_lines):
                exc.text = original_lines[exc.lineno - 1]
            raise
        if markers:
            names.update(node.id for node in ast.walk(tree) if isinstance(node, ast.Name))
            names.update(node.arg for node in ast.walk(tree) if isinstance(node, ast.arg))
            transformer = compiler._Compiler(source, filename, markers, names)
            tree = transformer.visit(tree)
            if transformer.used != set(markers):
                row, byte_col = next(x for x in markers if x not in transformer.used)
                line = io.StringIO(source).readlines()[row - 1]
                col = len(line.encode('utf-8')[:byte_col].decode('utf-8')) + 1
                raise SyntaxError('unsupported pipeline syntax', (filename, row, col, line))
            ast.fix_missing_locations(tree)
        return tree

    def check_complete(cell):
        if state['enabled'] and _has_pipeline(cell):
            cell = _probe_source(cell)
        return original_check(cell)

    guards = []
    cleanup = manager.cleanup_transforms
    for index, transform in enumerate(cleanup):
        if not _prompt_stripper(transform):
            continue

        def guarded(lines, transform=transform):
            if not state['enabled']:
                return transform(lines)
            source = ''.join(lines)
            # 9.1 also strips a prompt-looking second line *inside* a
            # multiline string, before Python tokenization. Preserve literals
            # containing >>> as well as real pipeline tokens.
            literal_prompt = any(token.type == tokenize.STRING and '>>>' in token.string
                                 for token in _tokens(source))
            return lines if _has_pipeline(source) or literal_prompt else transform(lines)
        cleanup[index] = guarded
        guards.append((transform, guarded))

    state.update({
        'compiler': shell.compile, 'had_instance_attr': compiler_had_instance_attr,
        'ast_parse': original_ast_parse, 'ast_wrapper': ast_parse,
        'manager': manager, 'guards': guards,
        'check': original_check, 'check_wrapper': check_complete,
    })
    object.__setattr__(shell, _STATE, state)
    shell.compile.ast_parse = ast_parse
    manager.check_complete = check_complete


def disable_pipeline(shell=None):
    """Remove this adapter only where the shell still owns its wrappers.

    Parameters
    ----------
    shell : default None
        IPython ``InteractiveShell``; ``None`` uses ``IPython.get_ipython()``.

    Returns
    -------
    ``None``.

    Examples
    --------
    >>> from sctidy.core.pipeline_interactive import disable_pipeline
    >>> disable_pipeline()
    """
    if shell is None:
        try:
            from IPython import get_ipython
            shell = get_ipython()
        except ImportError:
            shell = None
    if shell is None:
        return
    state = getattr(shell, _STATE, None)
    if state is None:
        return
    # Also deactivate wrappers retained or wrapped by third-party extensions.
    state['enabled'] = False
    compiler = state['compiler']
    if getattr(compiler, 'ast_parse', None) is state['ast_wrapper']:
        if state['had_instance_attr']:
            compiler.ast_parse = state['ast_parse']
        else:
            del compiler.ast_parse
    manager = state['manager']
    if manager.check_complete is state['check_wrapper']:
        manager.check_complete = state['check']
    # Mutate the current list, including a third-party copy, never restore a
    # snapshot. Only directly identifiable owned guards are replaced.
    cleanup = manager.cleanup_transforms
    for index, transform in enumerate(cleanup):
        for original, guarded in state['guards']:
            if transform is guarded:
                cleanup[index] = original
                break
    delattr(shell, _STATE)


def pipeline_enabled(shell=None):
    """Check owned parser/check hooks and guards, not arbitrary hook behavior.

    Parameters
    ----------
    shell : default None
        IPython ``InteractiveShell``; ``None`` uses ``IPython.get_ipython()``.

    Returns
    -------
    ``bool``.

    Examples
    --------
    >>> from sctidy.core.pipeline_interactive import pipeline_enabled
    >>> enabled = pipeline_enabled()
    """
    if shell is None:
        try:
            from IPython import get_ipython
            shell = get_ipython()
        except ImportError:
            shell = None
    state = getattr(shell, _STATE, None) if shell is not None else None
    if not state or not state['enabled']:
        return False
    if (shell.compile is not state['compiler']
            or shell.input_transformer_manager is not state['manager']
            or getattr(shell.compile, 'ast_parse', None) is not state['ast_wrapper']
            or state['manager'].check_complete is not state['check_wrapper']):
        return False
    cleanup = state['manager'].cleanup_transforms
    return (all(any(item is guarded for item in cleanup)
                for _, guarded in state['guards'])
            and not any(_prompt_stripper(item) for item in cleanup))


__all__ = ['enable_pipeline', 'disable_pipeline', 'pipeline_enabled']
