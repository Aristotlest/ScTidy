"""Explicit build of annotations/go_3.24_keys.sqlite from the OrgDb 3.24.6 sqlite files.

The keys snapshot pairs with go_3.24.sqlite (same OrgDb release) so that
enrichGO(keyType = "SYMBOL"/"ENSEMBL") key spaces and bitr(SYMBOL -> ENTREZID)
match R. Uses existing environments only; analysis calls never write it.
"""
import argparse
import hashlib
import json
import os
import sqlite3
import tempfile
import zlib
from contextlib import closing
from pathlib import Path

_TAXID = {'hsa': '9606', 'mmu': '10090'}
_PKG = {'hsa': 'org.Hs.eg.db/extdata/org.Hs.eg.sqlite', 'mmu': 'org.Mm.eg.db/extdata/org.Mm.eg.sqlite'}
_QUERY = {'SYMBOL': 'SELECT g.gene_id, t.symbol FROM gene_info t JOIN genes g ON t._id=g._id ORDER BY t.rowid',
          'ENSEMBL': 'SELECT g.gene_id, t.ensembl_id FROM ensembl t JOIN genes g ON t._id=g._id ORDER BY t.rowid'}


def build(library, output):
    output = Path(output).resolve()
    fd, tmp = tempfile.mkstemp(prefix='.' + output.name + '-', suffix='.tmp', dir=output.parent)
    os.close(fd)
    try:
        with closing(sqlite3.connect(tmp)) as dst:
            dst.executescript('CREATE TABLE metadata(name TEXT PRIMARY KEY, value TEXT NOT NULL);'
                              'CREATE TABLE key_map(species TEXT, key_type TEXT, pairs BLOB,'
                              ' PRIMARY KEY(species, key_type)) WITHOUT ROWID;')
            meta = {'schema_version': 'go-keys-1',
                    'compression': 'zlib newline-separated ENTREZID<TAB>KEY in OrgDb row order'}
            for species, rel in _PKG.items():
                path = Path(library) / rel
                meta[species + '_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
                with closing(sqlite3.connect(f'file:{path}?mode=ro', uri=True)) as src:
                    info = dict(src.execute('SELECT name, value FROM metadata'))
                    if info.get('TAXID') != _TAXID[species]:
                        raise ValueError('OrgDb TAXID mismatch')
                    meta[species + '_source_metadata'] = json.dumps(info, sort_keys=True)
                    for key_type, sql in _QUERY.items():
                        text = '\n'.join(f'{e}\t{k}' for e, k in src.execute(sql))
                        dst.execute('INSERT INTO key_map VALUES (?,?,?)',
                                    (species, key_type, zlib.compress(text.encode('ascii'), 9)))
            dst.executemany('INSERT INTO metadata VALUES (?,?)', meta.items())
            dst.commit()
        os.replace(tmp, output)
        tmp = None
    finally:
        if tmp is not None:
            os.unlink(tmp)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--r-library', type=Path, default=os.environ.get('SCTIDY_R_LIBS') or None,
                        required=not os.environ.get('SCTIDY_R_LIBS'),
                        help='R reference library (default: $SCTIDY_R_LIBS)')
    parser.add_argument('--output', type=Path, default=Path('annotations/go_3.24_keys.sqlite'))
    args = parser.parse_args()
    build(args.r_library, args.output)
    print(f'GO key snapshot: {args.output.stat().st_size} bytes', flush=True)
