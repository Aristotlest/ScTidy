"""Developer-only builder of the offline GO snapshot ``annotations/go_3.24.sqlite``.

Moved out of ``sctidy.core.gene_annotation_db`` (private ``_build_go_annotation_db``)
in version unification U1 (2026-11-26); the function body is unchanged. ORA only
reads the snapshot (``sctidy.stats._ora_data``) and never calls this builder.

Usage::

    python -B scripts/build_go_annotation_db.py --orgdb-hsa <org.Hs.eg.sqlite> \
        --orgdb-mmu <org.Mm.eg.sqlite> --go-db <GO.sqlite> \
        --reference-dir <export_reference_data.R output> --output <go_3.24.sqlite>
"""
from contextlib import closing
import argparse
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sctidy.core.gene_annotation_db import _SPECIES, _path, _ro  # noqa: E402


def build_go_annotation_db(orgdb_paths, go_db_path, db_path, *, reference_dir, overwrite=False):
    """Explicit developer-only GOALL snapshot builder; never invoked by ORA.

    orgdb_paths maps hsa/mmu to OrgDb SQLite files. reference_dir is the explicit
    output of benchmarks/ora/export_reference_data.R (GOSemSim 2.40 gotbl edge order,
    GO.db ancestor counts). Evidence codes are deliberately not filtered: R
    get_GO_data selects unique GOALL/ENTREZID pairs across all evidence codes.
    """
    import csv
    import hashlib
    import itertools
    import zlib

    target, go_path, ref = _path(db_path), _path(go_db_path), _path(reference_dir)
    sources = {s:_path(orgdb_paths[s]) for s in ('hsa','mmu')}
    if target in (*sources.values(),go_path):
        raise ValueError('GO snapshot target must differ from all sources')
    if target.exists() and not overwrite:
        raise FileExistsError(str(target))
    versions = dict(line.rsplit(' ',1) for line in (ref/'versions.txt').read_text().splitlines())
    expected = {'clusterProfiler':'4.22.0','GOSemSim':'2.40.0','GO.db':'3.24.0',
                'org.Hs.eg.db':'3.24.6','org.Mm.eg.db':'3.24.6'}
    if versions != expected:
        raise ValueError(f'Expected pinned ORA reference versions {expected}, received {versions}')
    fd, temporary = tempfile.mkstemp(prefix='.'+target.name+'-',suffix='.tmp',dir=target.parent)
    os.close(fd)
    try:
        with sqlite3.connect(temporary) as dst, closing(_ro(go_path)) as godb:
            dst.executescript('''
                CREATE TABLE metadata(name TEXT PRIMARY KEY,value TEXT NOT NULL);
                CREATE TABLE term(id TEXT PRIMARY KEY,description TEXT NOT NULL,ontology TEXT NOT NULL);
                CREATE TABLE membership(species TEXT,ontology TEXT,term_id TEXT,genes BLOB,
                                        PRIMARY KEY(species,ontology,term_id)) WITHOUT ROWID;
                CREATE TABLE edge(ontology TEXT,child TEXT,parent TEXT,relationship TEXT,ordinal INTEGER);
                CREATE TABLE ancestor_count(ontology TEXT,id TEXT,n INTEGER,PRIMARY KEY(ontology,id)) WITHOUT ROWID;
            ''')
            terms = list(godb.execute('SELECT go_id,term,ontology FROM go_term'))
            dst.executemany('INSERT INTO term VALUES (?,?,?)',terms)
            valid = {t for t,_,_ in terms}
            meta = {'schema_version':'ora-go-1','versions':json.dumps(versions,sort_keys=True),
                    'annotation_semantics':'GOALL; all evidence; unique term/gene pairs',
                    'compression':'zlib comma-separated ASCII ENTREZIDs',
                    'graph_semantics':'GOSemSim 2.40 gotbl original row order; first-path getSV'}
            inputs = {**sources,'GO.db':go_path,'graph':ref/'wang_graph.tsv'}
            for name,path in inputs.items():
                digest = hashlib.sha256()
                with path.open('rb') as handle:
                    for chunk in iter(lambda:handle.read(1024*1024),b''):
                        digest.update(chunk)
                meta[name+'_sha256'] = digest.hexdigest()
            with (ref/'wang_graph.tsv').open() as handle:
                reader = csv.DictReader(handle,delimiter='\t')
                dst.executemany('INSERT INTO edge VALUES (?,?,?,?,?)',
                    ((r['Ontology'],r['go_id'],r['parent'],r['relationship'],i)
                     for i,r in enumerate(reader)))
            dst.execute('CREATE INDEX edge_ont ON edge(ontology,ordinal)')
            for ontology in ('BP','CC','MF'):
                with (ref/f'{ontology}_ancestors.tsv').open() as handle:
                    dst.executemany('INSERT INTO ancestor_count VALUES (?,?,?)',
                        ((ontology,r['ID'],int(r['n'])) for r in csv.DictReader(handle,delimiter='\t')))
            for species,path in sources.items():
                with closing(_ro(path)) as src:
                    source_meta = dict(src.execute('SELECT name,value FROM metadata'))
                    if source_meta.get('TAXID') != _SPECIES[species][0]:
                        raise ValueError('OrgDb TAXID mismatch')
                    meta[species+'_source_metadata'] = json.dumps(source_meta,sort_keys=True)
                    for ontology in ('BP','CC','MF'):
                        rows = src.execute(f'SELECT DISTINCT a.go_id,g.gene_id FROM go_{ontology.lower()}_all a '
                                           'JOIN genes g ON a._id=g._id ORDER BY a.go_id,g.gene_id')
                        def records():
                            for term,group in itertools.groupby(rows,key=lambda r:r[0]):
                                genes = [g for _,g in group]
                                if term in valid:
                                    yield species,ontology,term,zlib.compress(','.join(genes).encode('ascii'),9)
                        dst.executemany('INSERT INTO membership VALUES (?,?,?,?)',records())
            dst.executemany('INSERT INTO metadata VALUES (?,?)',meta.items())
        # Abort before publishing an oversized build (wheel increase is <= file size).
        if os.path.getsize(temporary) > 80_000_000:
            raise ValueError(f'GO snapshot exceeds 80MB: {os.path.getsize(temporary)} bytes; not packaged')
        if target.exists() and not overwrite:
            raise FileExistsError(str(target))
        os.replace(temporary,target)
        temporary = None
    finally:
        if temporary is not None:
            os.unlink(temporary)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Build the offline OrgDb/GO.db 3.24 GOALL snapshot.')
    parser.add_argument('--orgdb-hsa', required=True, help='org.Hs.eg.db OrgDb SQLite file')
    parser.add_argument('--orgdb-mmu', required=True, help='org.Mm.eg.db OrgDb SQLite file')
    parser.add_argument('--go-db', required=True, help='GO.db SQLite file')
    parser.add_argument('--reference-dir', required=True,
                        help='output directory of benchmarks/ora/export_reference_data.R')
    parser.add_argument('--output', required=True, help='target SQLite path')
    parser.add_argument('--overwrite', action='store_true', help='replace an existing target')
    args = parser.parse_args(argv)
    build_go_annotation_db({'hsa': args.orgdb_hsa, 'mmu': args.orgdb_mmu}, args.go_db, args.output,
                           reference_dir=args.reference_dir, overwrite=args.overwrite)


if __name__ == '__main__':
    main()
