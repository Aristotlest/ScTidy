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
import sys
from pathlib import Path

__all__ = ['save_session', 'load_session']

FORMAT = 'sctidy-session'
FORMAT_VERSION = 1
_PACKAGES = ('sctidy', 'anndata', 'numpy', 'pandas', 'scipy', 'plotnine', 'matplotlib', 'cloudpickle')
_GZIP_MAGIC = b'\x1f\x8b'
SUFFIX = '.sctidy.pkl'          # + '.gz' when compressed; the name tells what the file is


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
        Output file ending in ``.sctidy.pkl.gz`` (``.sctidy.pkl`` with ``compress=False``), e.g.
        ``'analysis.sctidy.pkl.gz'``; the parent directory must exist.
    overwrite : default False
        Python bool. ``False`` raises ``FileExistsError`` when ``path`` exists.
    compress : default True
        Python bool. ``True`` gzip-compresses the file.

    Returns
    -------
    ``None``.

    Examples
    --------
    >>> from sctidy.session_io import save_session
    >>> save_session({'obj': obj, 'qc': qc}, 'analysis.sctidy.pkl.gz')
    """
    import cloudpickle
    for name, value in (('overwrite', overwrite), ('compress', compress)):
        if not isinstance(value, bool):
            raise TypeError(f'{name} must be True or False')
    dest = Path(path)
    if dest.is_dir():
        raise IsADirectoryError(f'{dest} is a directory; give a file path')
    suffix = SUFFIX + ('.gz' if compress else '')
    if not dest.name.endswith(suffix) or dest.name == suffix:
        other = SUFFIX if compress else SUFFIX + '.gz'
        hint = (f'; {other!r} is for compress={not compress}' if dest.name.endswith(other) else '')
        raise ValueError(f'session file name must end in {suffix!r} (compress={compress}), '
                         f'e.g. {"analysis" + suffix!r}; got {dest.name!r}{hint}')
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
            os.link(tmp, dest)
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
    >>> from sctidy.session_io import load_session
    >>> session = load_session('analysis.sctidy.pkl.gz')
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
            return pickle.load(stream)
        except Exception as exc:
            if changed:
                exc.add_note(f'saved with: {"; ".join(changed)}; load it in the saving environment')
            raise
