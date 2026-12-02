"""Explicit, metadata-only registry for local human/mouse regulon resources.

No downloads, backend imports, resource conversion, or analysis-result storage.
Assembly and provenance are caller declarations, not biological authentication.
"""

from datetime import date, datetime, timezone
import hashlib
from pathlib import Path
import re
import sqlite3
from urllib.parse import urlsplit

import pandas as pd
from sctidy._threads import single_threaded

__all__ = ["create_resource_db", "register_resources", "query_resources"]

_SPECIES = {"human": "hg38", "mouse": "mm10"}
_KINDS = {"ranking", "motif_annotations", "tf"}
_FIELDS = ["species", "assembly", "resource_kind", "path", "window", "version",
           "source_url", "source_date", "sha256", "file_size", "license_status",
           "hash_checked_at"]
_INPUT = {"species", "assembly", "resource_kind", "path", "window", "version",
          "source_url", "source_date", "expected_sha256"}
_SCHEMA = """
CREATE TABLE resources (
    species TEXT NOT NULL CHECK(species IN ('human', 'mouse')),
    assembly TEXT NOT NULL,
    resource_kind TEXT NOT NULL CHECK(resource_kind IN ('ranking','motif_annotations','tf')),
    path TEXT NOT NULL UNIQUE,
    window TEXT,
    version TEXT NOT NULL,
    source_url TEXT,
    source_date TEXT,
    sha256 TEXT NOT NULL,
    file_size INTEGER NOT NULL CHECK(file_size > 0),
    license_status TEXT NOT NULL CHECK(license_status = 'unverified'),
    hash_checked_at TEXT NOT NULL,
    CHECK((species = 'human' AND assembly = 'hg38') OR
          (species = 'mouse' AND assembly = 'mm10'))
);
CREATE UNIQUE INDEX resource_identity ON resources
    (species, assembly, resource_kind, coalesce(window, ''), version);
PRAGMA user_version = 1;
"""


def _text(value, name, nullable=False):
    if value is None and nullable:
        return None
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{name} must be a nonempty, trimmed string")
    return value


def _path(value, name):
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f"{name} must be an explicit path")
    return Path(value).expanduser().absolute()


def _connect(db_path, write=False):
    path = _path(db_path, "db_path")
    if not path.is_file():
        raise FileNotFoundError(f"Resource database does not exist: {path}")
    con = sqlite3.connect(path.as_uri() + ("?mode=rw" if write else "?mode=ro"), uri=True)
    try:
        if con.execute("PRAGMA user_version").fetchone()[0] != 1:
            raise ValueError("Unsupported resource database schema")
        columns = [r[1] for r in con.execute("PRAGMA table_info(resources)")]
        if columns != _FIELDS:
            raise ValueError("Invalid resource database schema")
    except Exception:
        con.close()
        raise
    return con


@single_threaded
def create_resource_db(db_path):
    """Create an empty SQLite registry explicitly; never overwrite an existing path.

    Return the absolute database Path. Its parent directory must already exist.

    Parameters
    ----------
    db_path : required
        Explicit path (str or ``Path``) of the database file to create. ``~`` is expanded and the
        path made absolute.

    Returns
    -------
    ``pathlib.Path``, the absolute path of the created database.

    Examples
    --------
    >>> from sctidy.sc_regulon_resources import create_resource_db
    >>> db_path = create_resource_db('scenic_resources.sqlite')
    """
    path = _path(db_path, "db_path")
    # Exclusive creation prevents silently accepting an unrelated database.
    with path.open("xb"):
        pass
    try:
        con = sqlite3.connect(path)
        try:
            con.executescript("BEGIN;\n" + _SCHEMA + "COMMIT;")
        finally:
            con.close()
    except Exception:
        path.unlink()
        raise
    return path


def _signature(stat):
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _inspect(path, kind, hash_file):
    if any(part.endswith(".part") for part in path.parts):
        raise ValueError(f"Partial resource is not allowed: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Resource is missing or not a regular file: {path}")
    before = path.stat()
    if before.st_size == 0:
        raise ValueError(f"Resource is empty: {path}")
    with path.open("rb") as handle:
        if kind == "ranking":
            if path.suffix != ".feather":
                raise ValueError(f"Ranking must remain a .feather file: {path}")
            if handle.read(6) != b"ARROW1" or before.st_size < 16:
                raise ValueError(f"Not a Feather V2 envelope: {path}")
            handle.seek(-6, 2)
            if handle.read(6) != b"ARROW1":
                raise ValueError(f"Incomplete Feather V2 envelope: {path}")
        digest = None
        if hash_file:
            handle.seek(0)
            sha = hashlib.sha256()
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                sha.update(block)
            digest = sha.hexdigest()
        if _signature(before) != _signature(path.stat()):
            raise ValueError(f"Resource changed during inspection: {path}")
    return before.st_size, digest


def _prepare(record):
    if not isinstance(record, dict):
        raise TypeError("Each resource must be a metadata dictionary")
    unknown = set(record) - _INPUT
    if unknown:
        raise ValueError(f"Unknown metadata fields: {sorted(unknown)}")
    species = _text(record.get("species"), "species")
    assembly = _text(record.get("assembly"), "assembly")
    if species not in _SPECIES or _SPECIES[species] != assembly:
        raise ValueError("species/assembly must be human/hg38 or mouse/mm10")
    kind = _text(record.get("resource_kind"), "resource_kind")
    if kind not in _KINDS:
        raise ValueError(f"resource_kind must be one of {sorted(_KINDS)}")
    path = _path(record.get("path"), "path")
    # Reject contradicting filename labels, but do not infer identity from names.
    labels = set(re.findall(r"(?<![a-z0-9])(hg38|mm10|hg19|mm9)(?![a-z0-9])", path.name.lower()))
    if labels - {assembly}:
        raise ValueError(f"Filename assembly conflicts with declared assembly: {path}")
    window = _text(record.get("window"), "window", nullable=kind != "ranking")
    version = _text(record.get("version"), "version")
    url = _text(record.get("source_url"), "source_url", nullable=True)
    if url is not None:
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError("source_url must be an HTTP(S) URL without credentials")
    source_date = _text(record.get("source_date"), "source_date", nullable=True)
    if source_date is not None:
        try:
            if date.fromisoformat(source_date).isoformat() != source_date:
                raise ValueError
        except ValueError as exc:
            raise ValueError("source_date must be YYYY-MM-DD or None; not local mtime") from exc
    expected = record.get("expected_sha256")
    if expected is not None and (not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected)):
        raise ValueError("expected_sha256 must be a lowercase SHA256 hex digest")
    size, sha = _inspect(path, kind, True)
    if expected is not None and sha != expected:
        raise ValueError(f"SHA256 mismatch: {path}")
    return (species, assembly, kind, str(path), window, version, url, source_date,
            sha, size, "unverified", datetime.now(timezone.utc).isoformat())


@single_threaded
def register_resources(db_path, resources):
    """Validate and hash a list of metadata dictionaries, then atomically register.

    Required keys: species, assembly, resource_kind, path, version; ranking also
    requires window. Optional: source_url, source_date (YYYY-MM-DD), expected_sha256.
    Identity is (species, assembly, resource_kind, window, version). Identical
    registrations are no-ops; changed bytes, path or provenance are conflicts.
    Return None. No caller-provided digest substitutes for reading actual bytes.

    Parameters
    ----------
    db_path : required
        Path of an existing registry created by ``create_resource_db`` (schema version is checked).
    resources : required
        Nonempty list or tuple of metadata dictionaries. Required keys: ``species`` (``'human'`` or
        ``'mouse'``), ``assembly`` (``'hg38'`` for human, ``'mm10'`` for mouse), ``resource_kind``
        (``'ranking'``, ``'motif_annotations'`` or ``'tf'``), ``path``, ``version``; ``window`` is
        required for ``'ranking'``. Optional keys: ``source_url`` (HTTP(S) URL without
        credentials), ``source_date`` (``YYYY-MM-DD``), ``expected_sha256`` (lowercase 64-character
        hex; the computed hash must match). Unknown keys are rejected. Rankings must be
        ``.feather`` files with a Feather V2 header and footer; empty, missing, ``.part`` files and
        filenames naming a conflicting assembly are rejected.

    Returns
    -------
    ``None``.

    Examples
    --------
    >>> from sctidy.sc_regulon_resources import register_resources
    >>> register_resources('scenic_resources.sqlite', [{'species': 'human', 'assembly': 'hg38', 'resource_kind': 'tf', 'path': 'allTFs_hg38.txt', 'version': '1.0'}])
    """
    if not isinstance(resources, (list, tuple)) or not resources:
        raise ValueError("resources must be a nonempty list or tuple of metadata dictionaries")
    rows = [_prepare(r) for r in resources]
    con = _connect(db_path, write=True)
    try:
        with con:
            for row in rows:
                old = con.execute(
                    "SELECT * FROM resources WHERE (species=? AND assembly=? AND resource_kind=? "
                    "AND coalesce(window,'')=coalesce(?,'') AND version=?) OR path=?",
                    (row[0], row[1], row[2], row[4], row[5], row[3]),
                ).fetchall()
                if old:
                    if len(old) != 1 or tuple(old[0][:-1]) != row[:-1]:
                        raise ValueError(f"Conflicting resource identity, path, bytes or provenance: {row[3]}")
                    continue
                con.execute("INSERT INTO resources VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", row)
    finally:
        con.close()


@single_threaded
def query_resources(db_path, *, species=None, assembly=None, resource_kind=None,
                    verify_hash=False, limit=None):
    """Return selected resources as a DataFrame, checking availability and size.

    verify_hash=True streams selected files and compares current SHA256; otherwise
    hash_verified is nullable boolean NA, NOT True. Cached sha256/hash_checked_at
    describe registration-time bytes. Empty selections retain the same columns.
    limit=0 is valid. No resource replacement, download, or database writes occur.

    Parameters
    ----------
    db_path : required
        Path of an existing registry.
    species : default None
        Filter: ``'human'`` or ``'mouse'``; ``None`` for no filter.
    assembly : default None
        Filter: ``'hg38'`` or ``'mm10'``; must agree with ``species`` when both are given.
    resource_kind : default None
        Filter: ``'ranking'``, ``'motif_annotations'`` or ``'tf'``.
    verify_hash : default False
        Strict bool. ``True`` re-hashes each selected file and raises if the SHA256 differs from
        the registered value.
    limit : default None
        Nonnegative integer maximum number of rows (``0`` is valid); ``None`` for all rows.

    Returns
    -------
    ``pandas.DataFrame`` with columns ``species``, ``assembly``, ``resource_kind``, ``path``,
    ``window``, ``version``, ``source_url``, ``source_date``, ``sha256``, ``file_size``,
    ``license_status`` (always ``'unverified'``), ``hash_checked_at`` (registration-time check),
    plus nullable-boolean ``available`` (always True; a failed availability/size check raises
    instead) and ``hash_verified`` (True only when ``verify_hash=True``, otherwise NA). Empty
    selections keep the same columns.

    Examples
    --------
    >>> from sctidy.sc_regulon_resources import query_resources
    >>> rankings = query_resources('scenic_resources.sqlite', species='human', resource_kind='ranking')
    """
    if type(verify_hash) is not bool:
        raise TypeError("verify_hash must be bool")
    if limit is not None and (type(limit) is not int or limit < 0):
        raise ValueError("limit must be a nonnegative integer or None")
    if species is not None and species not in _SPECIES:
        raise ValueError("species must be human or mouse")
    if assembly is not None and assembly not in _SPECIES.values():
        raise ValueError("assembly must be hg38 or mm10")
    if species is not None and assembly is not None and _SPECIES[species] != assembly:
        raise ValueError("species/assembly mismatch")
    if resource_kind is not None and resource_kind not in _KINDS:
        raise ValueError(f"resource_kind must be one of {sorted(_KINDS)}")
    conditions, params = [], []
    for name, value in (("species", species), ("assembly", assembly), ("resource_kind", resource_kind)):
        if value is not None:
            conditions.append(f"{name}=?")
            params.append(value)
    sql = "SELECT * FROM resources"
    if conditions:
        sql += " WHERE " + " AND ".join(conditions)
    sql += " ORDER BY species, assembly, resource_kind, window, version, path"
    if limit is not None:
        sql += " LIMIT ?"
        params.append(limit)
    con = _connect(db_path)
    try:
        frame = pd.read_sql_query(sql, con, params=params)
    finally:
        con.close()
    for row in frame.itertuples(index=False):
        size, sha = _inspect(Path(row.path), row.resource_kind, verify_hash)
        if size != row.file_size:
            raise ValueError(f"Resource size differs from registration: {row.path}")
        if verify_hash and sha != row.sha256:
            raise ValueError(f"Resource SHA256 differs from registration: {row.path}")
    frame["available"] = pd.array([True] * len(frame), dtype="boolean")
    frame["hash_verified"] = pd.array([True if verify_hash else pd.NA] * len(frame), dtype="boolean")
    return frame
