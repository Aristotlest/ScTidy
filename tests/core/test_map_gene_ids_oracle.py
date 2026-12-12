"""map_gene_ids against independent references on the real annotation sources.

* SYMBOL/ENSEMBL/ENTREZID directions: clusterProfiler::bitr on the SAME
  org.*.eg.db 3.24.6 SQLite the snapshot is built from (R 4.6.2 oracle library).
* UNIPROT directions: an independent parse of the recorded UniProt
  idmapping_selected.tab.gz and reviewed accession list
  (annotations/uniprot_idmapping.sources.json), restricted to OrgDb GeneIDs.

Snapshots are rebuilt into tmp; IDs are drawn deterministically.
"""
from tests import _paths
import gzip
import itertools
import json
from pathlib import Path
import sqlite3
import subprocess
import warnings

import numpy as np
import pytest

from sctidy.core import gene_annotation_db as gdb

ROOT = Path(__file__).resolve().parents[2]
RLIB = _paths.R_LIBS
ORGDB = {'hsa': RLIB / 'org.Hs.eg.db/extdata/org.Hs.eg.sqlite',
         'mmu': RLIB / 'org.Mm.eg.db/extdata/org.Mm.eg.sqlite'}
NAMES = {'hsa': 'human', 'mmu': 'mouse'}
TAXID = {'hsa': '9606', 'mmu': '10090'}
PREFIX = {'hsa': 'HUMAN', 'mmu': 'MOUSE'}
SOURCES = ROOT / 'annotations/uniprot_idmapping.sources.json'


def _uniprot_dir():
    if not SOURCES.exists():
        return None
    record = json.loads(SOURCES.read_text())
    directory = ROOT / record['local_directory']
    return directory if directory.is_dir() else None


UNIPROT = _uniprot_dir()
pytestmark = pytest.mark.skipif(
    not (all(p.exists() for p in ORGDB.values()) and UNIPROT is not None and
         all((UNIPROT / f'{PREFIX[s]}_{TAXID[s]}_idmapping_selected.tab.gz').exists() for s in ORGDB)),
    reason='org.*.eg.db or the recorded UniProt idmapping files missing')
OLD_TYPES = ('SYMBOL', 'ENSEMBL', 'ENTREZID')


def _files(sp):
    return (UNIPROT / f'{PREFIX[sp]}_{TAXID[sp]}_idmapping_selected.tab.gz',
            UNIPROT / f'reviewed_{TAXID[sp]}.list')


@pytest.fixture(scope='module')
def snapshots(tmp_path_factory):
    out = {}
    for sp, src in ORGDB.items():
        path = tmp_path_factory.mktemp('xref') / f'{sp}.sqlite'
        table, listed = _files(sp)
        gdb.build_gene_annotation_db(src, path, species=NAMES[sp], source_version='3.24.6',
                                     uniprot_path=table, uniprot_reviewed_path=listed,
                                     uniprot_version='2026_04')
        out[sp] = path
    return out


def _orgdb_ids(sp, rng):
    con = sqlite3.connect(f'file:{ORGDB[sp]}?mode=ro', uri=True)
    q = lambda sql: [r[0] for r in con.execute(sql)]
    values = {'SYMBOL': q('SELECT symbol FROM gene_info ORDER BY symbol'),
              'ENTREZID': q('SELECT gene_id FROM genes ORDER BY gene_id'),
              'ENSEMBL': q('SELECT DISTINCT ensembl_id FROM ensembl ORDER BY ensembl_id')}
    # one-to-many cases on purpose: Ensembl genes shared by several Entrez genes
    shared = q('SELECT ensembl_id FROM ensembl GROUP BY ensembl_id HAVING COUNT(DISTINCT _id) > 1 '
               'ORDER BY ensembl_id')
    con.close()
    ids = {k: [v[i] for i in sorted(rng.choice(len(v), 60, replace=False))] for k, v in values.items()}
    ids['ENSEMBL'] += shared[:5]
    ids['SYMBOL'] += ['not-a-gene']
    ids['ENTREZID'] += ['999999999']
    ids['ENSEMBL'] += ['ENSG99999999999' if sp == 'hsa' else 'ENSMUSG99999999999']
    return ids


def _mapped(frame):
    return {(a, b) for a, b in zip(frame['from_id'], frame['to_id']) if isinstance(b, str)}


def _run(ids, sp, from_type, to_type, db):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        return gdb.map_gene_ids(ids, from_type=from_type, to_type=to_type, species=NAMES[sp], db_path=db)


@pytest.mark.parametrize('sp', ['hsa', 'mmu'])
def test_orgdb_directions_match_bitr(tmp_path, snapshots, sp):
    ids = _orgdb_ids(sp, np.random.default_rng(20261201 if sp == 'hsa' else 20261202))
    (tmp_path / 'ids.json').write_text(json.dumps(ids))
    package = 'org.Hs.eg.db' if sp == 'hsa' else 'org.Mm.eg.db'
    (tmp_path / 'oracle.R').write_text(f'''suppressPackageStartupMessages({{
  library(clusterProfiler); library({package}); library(jsonlite)}})
stopifnot(as.character(packageVersion("{package}")) == "3.24.6")
ids <- fromJSON("ids.json")
types <- c("SYMBOL", "ENSEMBL", "ENTREZID")
out <- list()
for (f in types) for (t in setdiff(types, f)) {{
  r <- suppressWarnings(suppressMessages(bitr(ids[[f]], fromType = f, toType = t, OrgDb = {package})))
  out[[paste(f, t, sep = ">")]] <- unique(r[, c(f, t)])
}}
writeLines(toJSON(out, dataframe = "values"), "bitr.json")
''')
    proc = subprocess.run([_paths.RSCRIPT, '--vanilla', 'oracle.R'], cwd=tmp_path, capture_output=True,
                          text=True, timeout=600, env=_paths.r_env())
    if proc.returncode:
        pytest.skip(f'clusterProfiler/jsonlite unavailable: {proc.stderr.strip()[-300:]}')
    want = json.loads((tmp_path / 'bitr.json').read_text())
    for from_type, to_type in itertools.permutations(OLD_TYPES, 2):
        got = _run(ids[from_type], sp, from_type, to_type, snapshots[sp])
        expected = {tuple(x) for x in want[f'{from_type}>{to_type}']}
        assert _mapped(got) == expected, (from_type, to_type)
        # bitr drops unmapped inputs; scTidy keeps exactly those with a missing to_id
        assert set(got.loc[got['to_id'].isna(), 'from_id']) == set(ids[from_type]) - {a for a, _ in expected}
        assert got['from_id'].drop_duplicates().tolist() == ids[from_type]
    # versioned Ensembl inputs map like their unversioned base
    versioned = [x + '.12' for x in ids['ENSEMBL']]
    got = _run(versioned, sp, 'ENSEMBL', 'SYMBOL', snapshots[sp])
    base = _run(ids['ENSEMBL'], sp, 'ENSEMBL', 'SYMBOL', snapshots[sp])
    assert got['to_id'].tolist() == base['to_id'].tolist()
    assert got['from_id'].tolist() == [x + '.12' for x in base['from_id']]


@pytest.fixture(scope='module')
def uniprot_reference():
    """Independent parse: reviewed accession -> set of OrgDb GeneIDs."""
    out = {}
    for sp in ORGDB:
        table, listed = _files(sp)
        reviewed = {line.strip() for line in listed.read_text().splitlines() if line.strip()}
        with sqlite3.connect(f'file:{ORGDB[sp]}?mode=ro', uri=True) as con:
            genes = {r[0] for r in con.execute('SELECT gene_id FROM genes')}
        forward, unreviewed = {}, []
        with gzip.open(table, 'rt') as handle:
            for row in (line.rstrip('\n').split('\t') for line in handle):
                if row[0] not in reviewed:
                    if len(unreviewed) < 20 and row[2]:
                        unreviewed.append(row[0])
                    continue
                assert row[12] == TAXID[sp]
                hits = {g.strip() for g in row[2].split(';')} & genes
                if hits:
                    forward[row[0]] = hits
        out[sp] = forward, sorted(reviewed - forward.keys()), unreviewed
    return out


@pytest.mark.parametrize('sp', ['hsa', 'mmu'])
def test_uniprot_directions_match_idmapping_file(snapshots, uniprot_reference, sp):
    forward, without_gene, unreviewed = uniprot_reference[sp]
    rng = np.random.default_rng(31 if sp == 'hsa' else 32)
    accessions = sorted(forward)
    sample = [accessions[i] for i in sorted(rng.choice(len(accessions), 300, replace=False))]
    sample += without_gene[:10] + unreviewed[:10]
    got = _run(sample, sp, 'UNIPROT', 'ENTREZID', snapshots[sp])
    assert _mapped(got) == {(a, g) for a in sample for g in forward.get(a, ())}
    missing = set(got.loc[got['to_id'].isna(), 'from_id'])
    assert missing == set(without_gene[:10]) | set(unreviewed[:10])
    # reverse direction: every reviewed accession of a gene, nothing else
    reverse = {}
    for accession, genes in forward.items():
        for gene in genes:
            reverse.setdefault(gene, set()).add(accession)
    genes = sorted(reverse)
    picked = [genes[i] for i in sorted(rng.choice(len(genes), 300, replace=False))]
    back = _run(picked, sp, 'ENTREZID', 'UNIPROT', snapshots[sp])
    assert _mapped(back) == {(g, a) for g in picked for a in reverse[g]}
    assert not back['to_id'].isna().any()
    # UNIPROT -> SYMBOL is the composition through ENTREZID, deduplicated per input
    via = _run(sample[:100], sp, 'UNIPROT', 'SYMBOL', snapshots[sp])
    entrez = _run(sorted({g for a in sample[:100] for g in forward.get(a, ())}), sp, 'ENTREZID', 'SYMBOL',
                  snapshots[sp])
    symbol = {}
    for g, s in _mapped(entrez):
        symbol.setdefault(g, set()).add(s)
    assert _mapped(via) == {(a, s) for a in sample[:100] for g in forward.get(a, ()) for s in symbol.get(g, ())}
    assert not via.duplicated().any()
