"""Save and load a Python session checkpoint: any objects, one file (like R ``save``/``load``).

``save_session`` pickles one object (typically a dict of results: ``sctidy_object``,
``sctidy_dict``, plots, tables) with ``cloudpickle``, which also handles the plotnine
figures that the standard ``pickle`` cannot. The file starts with a small header that
records the format and the package versions; ``load_session`` warns when they differ
from the running environment.

A session file is a short-term checkpoint for the same environment, not an archive:
unpickling depends on the installed package versions, and it runs code, so load only
files you trust. Keep data in ``.h5ad`` (``sctidy_object.write_h5ad``,
``sctidy_dict.write_h5ad``) and figures as image files for the long term.
"""
import gzip
import os
import pickle
import secrets
import shutil
import sys
from pathlib import Path

__all__ = ['save_session', 'load_session']

FORMAT = 'sctidy-session'
FORMAT_VERSION = 1
_PACKAGES = ('sctidy', 'anndata', 'numpy', 'pandas', 'scipy', 'plotnine', 'matplotlib', 'cloudpickle')
_GZIP_MAGIC = b'\x1f\x8b'


class _Unpickler(pickle.Unpickler):
    """Resolves scTidy modules, classes and functions saved under their 0.5.x module paths."""

    def find_class(self, module, name):
        from sctidy._utils.former_paths import MODULES, NAMES
        if module.startswith('cloudpickle') and name == 'subimport':
            # cloudpickle pickles a module referenced by a by-value function (a lambda using
            # ``tv = sctidy.verbs``) as subimport('<module name>').
            return _subimport
        target = NAMES.get(f'{module}:{name}') or MODULES.get(module)
        return super().find_class(target or module, name)


def _subimport(name):
    from importlib import import_module
    from sctidy._utils.former_paths import MODULES
    return import_module(MODULES.get(name, name))


def _versions():
    from importlib import metadata
    out = {'python': '.'.join(map(str, sys.version_info[:3]))}
    for name in _PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def save_session(objects, path, *, overwrite=False, compress=True):
    """Saves any Python object (e.g. a dict of results) to one session file.

    Parameters
    ----------
    objects : required
        The object to save, usually a dict such as ``{'obj': obj, 'qc': qc}``; everything it
        references is saved with it.
    path : required
        Output file (e.g. ``'analysis.session.gz'``); the parent directory must exist.
    overwrite : default False
        Python bool. ``False`` raises ``FileExistsError`` when ``path`` exists.
    compress : default True
        Python bool. ``True`` gzip-compresses the file.

    Returns
    -------
    ``None``.

    Examples
    --------
    >>> from sctidy.io.session_io import save_session
    >>> save_session({'obj': obj, 'qc': qc}, 'analysis.session.gz')
    """
    import cloudpickle
    for name, value in (('overwrite', overwrite), ('compress', compress)):
        if not isinstance(value, bool):
            raise TypeError(f'{name} must be True or False')
    dest = Path(path)
    if dest.is_dir():
        raise IsADirectoryError(f'{dest} is a directory; give a file path')
    if not dest.parent.is_dir():
        raise FileNotFoundError(f'parent directory {dest.parent} does not exist')
    if dest.exists() and not overwrite:
        raise FileExistsError(f'{dest} exists; pass overwrite=True to replace it')
    from datetime import datetime, timezone
    header = {'format': FORMAT, 'format_version': FORMAT_VERSION,
              'created': datetime.now(timezone.utc).isoformat(timespec='seconds'),
              'versions': _versions(), 'object_type': type(objects).__qualname__}
    tmp = dest.with_name(f'.{dest.name}.{secrets.token_hex(6)}.tmp')
    try:
        with (gzip.open(tmp, 'wb', compresslevel=6) if compress else open(tmp, 'wb')) as stream:
            pickle.dump(header, stream, protocol=pickle.HIGHEST_PROTOCOL)
            cloudpickle.dump(objects, stream, protocol=pickle.HIGHEST_PROTOCOL)
        if overwrite:
            os.replace(tmp, dest)
        else:                          # fails if dest appeared meanwhile; never clobbers
            try:
                os.link(tmp, dest)
            except FileExistsError:
                raise
            except OSError:            # no hard links here (FAT, some network mounts)
                with open(dest, 'xb') as target:          # exclusive create: never clobbers
                    try:
                        with open(tmp, 'rb') as source:
                            shutil.copyfileobj(source, target)
                    except BaseException:
                        target.close()
                        dest.unlink()
                        raise
    finally:
        if tmp.exists():
            tmp.unlink()


def load_session(path):
    """Loads the object saved by ``save_session``; load trusted files only.

    Parameters
    ----------
    path : required
        File written by ``save_session`` (compressed or not).

    Returns
    -------
    The saved object, with its original types (e.g. a ``dict`` of ``sctidy_object``,
    ``sctidy_dict`` and plots).

    Examples
    --------
    >>> from sctidy.io.session_io import load_session
    >>> session = load_session('analysis.session.gz')
    >>> qc = session['qc']
    """
    import warnings
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f'{src} not found')
    with open(src, 'rb') as probe:
        packed = probe.read(2) == _GZIP_MAGIC
    with (gzip.open(src, 'rb') if packed else open(src, 'rb')) as stream:
        try:
            header = pickle.load(stream)
        except Exception as exc:
            raise ValueError(f'{src} is not a sctidy session file') from exc
        if not isinstance(header, dict) or header.get('format') != FORMAT:
            raise ValueError(f'{src} is not a sctidy session file')
        version = header.get('format_version')
        if not isinstance(version, int) or version > FORMAT_VERSION:
            raise ValueError(f'{src} has session format_version {version!r}; this sctidy reads up to '
                             f'{FORMAT_VERSION} (update sctidy)')
        saved, now = header.get('versions') or {}, _versions()
        changed = [f'{k} {saved.get(k)} -> {now.get(k)}' for k in sorted(set(saved) | set(now))
                   if saved.get(k) != now.get(k)]
        if changed:
            warnings.warn(f'{src} was saved with other package versions ({"; ".join(changed)}); '
                          'objects may load incompletely or behave differently', UserWarning, stacklevel=2)
        import cloudpickle  # noqa: F401  (by-value functions in the payload refer to it)
        try:
            return _Unpickler(stream).load()
        except Exception as exc:
            if changed:
                exc.add_note(f'saved with: {"; ".join(changed)}; load it in the saving environment')
            raise
