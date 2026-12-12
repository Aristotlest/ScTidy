"""R oracles for the gene-ID helpers against r_scripts convert_gene_ids_to_symbol.R
and add_enrichment_gene_symbols.R. The Python snapshot is built from the SAME
org.*.eg.db SQLite that R uses (R 4.6.2 oracle library, OrgDb 3.24.6) into tmp, so differences are
algorithmic, not annotation-release differences. IDs are drawn
deterministically from that SQLite; R runs via Rscript --vanilla in tmp only.
"""
from tests import _paths
import functools
import os
from pathlib import Path
import sqlite3
import subprocess

import numpy as np
import pandas as pd
import pytest

from sctidy.core import gene_annotation_db as gdb
from sctidy.stats import overrepresentation as ora

RSCRIPT = _paths.RSCRIPT
RLIB = _paths.R_LIBS
RDIR = _paths.R_SCRIPTS_DIR
NAMES = {'hsa': 'human', 'mmu': 'mouse'}
ORGDB = {'hsa': RLIB / 'org.Hs.eg.db/extdata/org.Hs.eg.sqlite',
         'mmu': RLIB / 'org.Mm.eg.db/extdata/org.Mm.eg.sqlite'}
pytestmark = pytest.mark.skipif(
    not (os.path.exists(RSCRIPT) and all(p.exists() for p in ORGDB.values())
         and (RDIR / 'convert_gene_ids_to_symbol.R').exists()),
    reason='R, org.*.eg.db or r_scripts missing')


@pytest.fixture(scope='module')
def snapshots(tmp_path_factory):
    out = {}
    for sp, src in ORGDB.items():
        path = tmp_path_factory.mktemp('orgdb') / f'{sp}.sqlite'
        gdb.build_gene_annotation_db(src, path, species=NAMES[sp], source_version='3.24.6')
        out[sp] = path
    return out


def _sample_ids(sp, rng, keep_trio_symbol=True):
    con = sqlite3.connect(f'file:{ORGDB[sp]}?mode=ro', uri=True)
    q = lambda sql: [r[0] for r in con.execute(sql)]
    symbols = q('SELECT symbol FROM gene_info ORDER BY symbol')
    entrez = q('SELECT gene_id FROM genes ORDER BY gene_id')
    ens = q('SELECT DISTINCT ensembl_id FROM ensembl ORDER BY ensembl_id')
    ambiguous = q('SELECT ensembl_id FROM ensembl GROUP BY ensembl_id '
                  'HAVING COUNT(DISTINCT _id) > 1 ORDER BY ensembl_id')
    # One gene reachable three ways -> duplicate_symbol suffixing on all of them.
    trio = con.execute('SELECT i.symbol, g.gene_id, e.ensembl_id FROM gene_info i '
                       'JOIN genes g ON g._id=i._id JOIN ensembl e ON e._id=i._id '
                       'ORDER BY g.gene_id LIMIT 1').fetchone()
    con.close()
    pick = lambda v, n: [v[i] for i in sorted(rng.choice(len(v), n, replace=False))]
    ids = pick(symbols, 25) + pick(entrez, 25) + pick(ens, 15) + pick(ambiguous, 5)
    ids += [e + '.7' for e in pick(ens, 5)]
    ids += list(trio) if keep_trio_symbol else list(trio[1:])
    other = 'ENSMUSG00000000001' if sp == 'hsa' else 'ENSG00000000003'
    ids += ['999999999', 'ENSG99999999999', other, 'not-a-gene', 'LOC_fake']
    ids = list(dict.fromkeys(ids))
    order = rng.permutation(len(ids))
    return [ids[i] for i in order]


def _run_r(tmp_path, script):
    (tmp_path / 'oracle.R').write_text(script)
    proc = subprocess.run([RSCRIPT, '--vanilla', 'oracle.R'], cwd=tmp_path,
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-3000:]
    return proc


# keep_trio_symbol=False under an explicit keytype avoids the documented
# collision (the bare SYMBOL row keeps its name while its ENTREZ/ENSEMBL row maps
# to it); the collision itself is covered by the error-parity cases.
CASES = [('hsa', 'auto', True), ('mmu', 'auto', True), ('hsa', 'ENTREZID', False),
         ('hsa', 'ENSEMBL', False), ('mmu', 'SYMBOL', True), ('hsa', 'ENTREZID', True),
         ('mmu', 'ENSEMBL', True)]
COLLISION_CASES = {('hsa', 'ENTREZID', True), ('mmu', 'ENSEMBL', True)}


@pytest.mark.parametrize('sp, from_type, keep', CASES)
def test_bulk_mapping_matches_r(tmp_path, snapshots, sp, from_type, keep):
    ids = _sample_ids(sp, np.random.default_rng(20261121 + CASES.index((sp, from_type, keep))), keep)
    pd.DataFrame({'gene': ids, 'value': np.arange(len(ids), dtype=float)}).to_csv(
        tmp_path / 'in.tsv', sep='\t', index=False)
    species = 'human' if sp == 'hsa' else 'mouse'
    _run_r(tmp_path, f'''suppressPackageStartupMessages({{
  library(AnnotationDbi); library(clusterProfiler)}})
stopifnot(as.character(packageVersion("{'org.Hs.eg.db' if sp == 'hsa' else 'org.Mm.eg.db'}")) == "3.24.6")
source("{RDIR / 'convert_gene_ids_to_symbol.R'}")
d <- read.delim("in.tsv", stringsAsFactors = FALSE, colClasses = c("character", "numeric"))
res <- tryCatch(suppressWarnings(suppressMessages(convert_gene_ids_to_symbol(
  d, species = "{species}", from_type = "{from_type}", return_type = "both"))),
  error = function(e) {{ writeLines(conditionMessage(e), "error.txt"); quit(save = "no", status = 0) }})
stopifnot(identical(res$bulk_data$value, d$value))
write.table(res$mapping, "mapping.tsv", sep = "\\t", quote = FALSE, row.names = FALSE, na = "<NA>")
''')
    call = functools.partial(gdb.convert_gene_ids_to_symbol,
        pd.DataFrame({'gene': ids, 'value': np.arange(len(ids), dtype=float)}),
        species=species, gene_column='gene', from_type=from_type, db_path=snapshots[sp])
    # An explicit non-SYMBOL keytype with the bare SYMBOL kept must hit the R collision.
    assert (tmp_path / 'error.txt').exists() == ((sp, from_type, keep) in COLLISION_CASES)
    if (tmp_path / 'error.txt').exists():
        assert 'collision' in (tmp_path / 'error.txt').read_text()
        with pytest.raises(ValueError, match='collision'):
            call()
        return
    want = pd.read_csv(tmp_path / 'mapping.tsv', sep='\t', dtype=str, keep_default_na=False,
                       na_values=['<NA>'])
    got = call()
    m = got['mapping']
    assert list(m.columns) == list(want.columns)
    for col in ('original_id', 'lookup_id', 'from_type', 'symbol', 'output_id', 'status'):
        a = m[col].where(m[col].notna(), None).tolist()
        b = want[col].where(want[col].notna(), None).tolist()
        assert a == b, (col, [(x, y) for x, y in zip(a, b) if x != y][:5])
    assert m['duplicate_symbol'].tolist() == (want['duplicate_symbol'] == 'TRUE').tolist()
    assert got['bulk_data']['gene'].tolist() == want['output_id'].tolist()
    statuses = set(m['status'])
    if from_type == 'auto':
        assert {'symbol', 'mapped', 'ambiguous_kept', 'unmapped_kept', 'unrecognized_kept'} <= statuses
        assert m['duplicate_symbol'].sum() >= 3


@pytest.mark.parametrize('sp', ['hsa', 'mmu'])
def test_enrichment_symbols_match_r(tmp_path, snapshots, sp, monkeypatch):
    con = sqlite3.connect(f'file:{ORGDB[sp]}?mode=ro', uri=True)
    entrez = [r[0] for r in con.execute('SELECT gene_id FROM genes ORDER BY gene_id')]
    con.close()
    rng = np.random.default_rng(7 if sp == 'hsa' else 8)
    rows = []
    for k in (1, 3, 6, 12):
        ids = [entrez[i] for i in rng.choice(len(entrez), k, replace=False)]
        rows.append('/'.join(ids))
    rows += [rows[1].replace('/', ' / '), '999999999/' + rows[0], '', ' ']
    table = pd.DataFrame({'ID': [f'GO:{i:07d}' for i in range(len(rows))], 'geneID': rows,
                          'pvalue': np.linspace(1e-6, 1e-2, len(rows))})
    table.to_csv(tmp_path / 'in.tsv', sep='\t', index=False)
    _run_r(tmp_path, f'''suppressPackageStartupMessages(library(AnnotationDbi))
source("{RDIR / 'add_enrichment_gene_symbols.R'}")
d <- read.delim("in.tsv", stringsAsFactors = FALSE, colClasses = c("character", "character", "numeric"),
                na.strings = character())
d <- rbind(d, data.frame(ID = "GO:NA", geneID = NA_character_, pvalue = 1))
res <- suppressWarnings(add_enrichment_gene_symbols(d, organism = "{sp}"))
write.table(res, "out.tsv", sep = "\\t", quote = FALSE, row.names = FALSE, na = "<NA>")
''')
    want = pd.read_csv(tmp_path / 'out.tsv', sep='\t', dtype=str, keep_default_na=False,
                       na_values=['<NA>'])
    py_in = pd.concat([table, pd.DataFrame({'ID': ['GO:NA'], 'geneID': [None], 'pvalue': [1.]})],
                      ignore_index=True)
    monkeypatch.setattr(gdb, 'convert_gene_ids',
                        functools.partial(gdb.convert_gene_ids, db_path=snapshots[sp]))
    with pytest.warns(UserWarning, match='unmapped'):
        got = ora.add_enrichment_gene_symbols(py_in, species=NAMES[sp], gene_id_column='geneID',
                                              gene_symbol_column='SYMBOL')
    a = [None if pd.isna(v) else v for v in got['SYMBOL']]
    b = [None if pd.isna(v) else v for v in want['SYMBOL']]
    assert a == b
