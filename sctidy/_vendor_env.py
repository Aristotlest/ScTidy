"""Private run hygiene for wrapped vendor executables (SAW, Space Ranger, Cell Ranger, STARsolo).

Two measures, decided 2026-11-29 ("filter before launch, clean after the run"):

1. ``vendor_env`` builds an allowlisted child environment. Only names the tools
   need are passed (values unchanged); everything else, and any allowed name
   that still looks like a credential, is dropped.
2. ``redact_environ_log`` / ``redact_martian_logs`` rewrite vendor logs that
   dump the process environment as ``<timestamp> [environ] NAME=value`` lines:
   every such line keeps timestamp, tag and NAME, the value becomes
   ``REDACTED``. Any other line containing the exact value of a credential-like
   variable of the *parent* environment has that value replaced too. Lines are
   never removed. Records contain paths and counts only, never values.
"""
import copy
import io
import os
import posixpath
import re
import stat
import tarfile
import tempfile
from pathlib import Path

# Credential-like variable names (same pattern as the former SAW denylist).
CREDENTIAL_NAME = re.compile(r'KEY|TOKEN|SECRET|PASSW|CREDENTIAL|COOKIE|AUTH|SESSION|PRIVATE', re.I)
REDACTED = '<redacted by scTidy>'
_REDACTED = REDACTED.encode()

# Process basics: executable lookup, home/user identity, shell, locale, time
# zone, temporary directories and the dynamic-loader path.
BASE_NAMES = ('PATH', 'HOME', 'USER', 'LOGNAME', 'SHELL', 'LANG', 'LANGUAGE', 'TZ',
              'TMPDIR', 'TMP', 'TEMP', 'LD_LIBRARY_PATH')
BASE_PREFIXES = ('LC_',)
# Thread variables: passed through when the caller has them; wrappers that pin
# them (Cell Ranger, STARsolo) set them explicitly via ``threads``.
THREAD_NAMES = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS')
# Martian runtime settings documented by 10x (e.g. MRO_DISK_SPACE_CHECK).
MARTIAN_PREFIXES = ('MRO_',)
# Values shorter than this are not treated as secrets in the defence-in-depth
# scan; matching e.g. "1" would rewrite unrelated log lines.
MIN_SECRET_LENGTH = 8

_STAMP = rb'\d{4}-\d\d-\d\d \d\d:\d\d:\d\d '
_STAMPED = re.compile(_STAMP + rb'\[')
_ENVIRON = re.compile(rb'^(?P<head>' + _STAMP + rb'\[environ\s*\]\s+)(?P<name>[^=\r\n]+)=')


def vendor_env(*, martian=False, threads=None):
    """Allowlisted environment for a vendor child process.

    ``martian=True`` additionally passes ``MRO_*`` (Cell Ranger / Space Ranger).
    ``threads`` maps thread variables to the values the wrapper pins.
    """
    prefixes = BASE_PREFIXES + (MARTIAN_PREFIXES if martian else ())
    env = {k: v for k, v in os.environ.items()
           if (k in BASE_NAMES or k in THREAD_NAMES or k.startswith(prefixes))
           and not CREDENTIAL_NAME.search(k)}
    for key, value in (threads or {}).items():
        if key not in THREAD_NAMES: raise ValueError(f'not a thread variable: {key}')
        env[key] = value
    return env


def pinned_threads(value='1'):
    """The thread pinning Cell Ranger and STARsolo wrappers apply."""
    return {key: value for key in THREAD_NAMES}


def _secret_values():
    # Read from the parent environment only to find and replace; never logged or returned.
    found = set()
    for key, value in os.environb.items():
        if CREDENTIAL_NAME.search(key.decode('utf-8', 'replace')) and len(value) >= MIN_SECRET_LENGTH:
            found.add(value)
    return sorted(found, key=len, reverse=True)


def _redact_bytes(data, secrets):
    lines = data.split(b'\n')
    environ = secret = changed = 0
    in_environ = False
    for i, line in enumerate(lines):
        new = line
        match = _ENVIRON.match(line)
        if match:
            environ += 1; in_environ = True
            new = match['head'] + match['name'] + b'=' + _REDACTED + (b'\r' if line.endswith(b'\r') else b'')
        elif in_environ and line.strip() and not _STAMPED.match(line):
            # Continuation of a multi-line environment value.
            environ += 1
            new = _REDACTED + (b'\r' if line.endswith(b'\r') else b'')
        else:
            in_environ = False
            for value in secrets:
                if value in new: new = new.replace(value, _REDACTED)
            if new != line: secret += 1
        if new != line:
            lines[i] = new; changed += 1
    return b'\n'.join(lines), {'environ_lines': environ, 'secret_value_lines': secret, 'redacted_lines': changed}


def _atomic_replace(path, write):
    mode = stat.S_IMODE(path.stat().st_mode)
    fd, tmp = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.sctidy-redact', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            write(stream); stream.flush(); os.fsync(stream.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp): os.unlink(tmp)
        raise


def _empty(path, exists=False):
    return {'path': str(path), 'exists': exists, 'environ_lines': 0, 'secret_value_lines': 0, 'redacted_lines': 0}


def _regular(path):
    if path.is_symlink(): raise RuntimeError(f'refusing to rewrite symlinked vendor log {path}')
    return path.is_file()


def redact_environ_log(path, *, secrets=None):
    """Redact ``[environ]`` values (and parent credential values) in one text log, atomically."""
    path = Path(path)
    if not _regular(path): return _empty(path)
    secrets = _secret_values() if secrets is None else secrets
    data = path.read_bytes()
    new, counts = _redact_bytes(data, secrets)
    if new != data: _atomic_replace(path, lambda stream: stream.write(new))
    return {'path': str(path), 'exists': True, **counts}


def _redact_archive(path, secrets):
    """Rewrite the ``_log`` members of a Martian ``.mri.tgz``; other members are copied unchanged."""
    record = {**_empty(path, True), 'members': []}
    updates = {}
    with tarfile.open(path, 'r:gz') as src:
        for member in src:
            if member.isfile() and posixpath.basename(member.name) == '_log':
                data = src.extractfile(member).read()
                new, counts = _redact_bytes(data, secrets)
                for key in ('environ_lines', 'secret_value_lines', 'redacted_lines'): record[key] += counts[key]
                if new != data: updates[member.name] = new; record['members'].append(member.name)
    if not updates: return record
    def write(stream):
        with tarfile.open(path, 'r:gz') as src, tarfile.open(fileobj=stream, mode='w:gz', format=src.format,
                                                            pax_headers=src.pax_headers) as dst:
            for member in src:
                if member.name in updates and member.isfile():
                    info = copy.copy(member); info.size = len(updates[member.name])
                    dst.addfile(info, io.BytesIO(updates[member.name]))
                else:
                    dst.addfile(member, src.extractfile(member) if member.isfile() else None)
    _atomic_replace(path, write)
    return record


def redact_martian_logs(run_dir, sample_id):
    """Redact the Martian pipestance ``_log`` and its copy inside ``<sample_id>.mri.tgz``."""
    run_dir = Path(run_dir); secrets = _secret_values()
    records = [redact_environ_log(run_dir / '_log', secrets=secrets)]
    archive = run_dir / f'{sample_id}.mri.tgz'
    records.append(_redact_archive(archive, secrets) if _regular(archive) else {**_empty(archive), 'members': []})
    return records


def total_redacted(records):
    return sum(r['redacted_lines'] for r in records)
