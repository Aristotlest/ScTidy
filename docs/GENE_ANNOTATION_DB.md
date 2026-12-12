# Offline SQLite Gene Annotation

The public low-level conversion is now `convert_gene_ids`. Its default same-species behaviour is unchanged; explicit MGI human-mouse conversion and the local builder are described in [GENE_HOMOLOGY.md](GENE_HOMOLOGY.md). High-level feature annotation always uses `target_species=None` and does not convert the QC species.

The everyday analysis entry point is [annotate_sc_features](SC_FEATURE_ANNOTATION.md): pass only `species`, and the internal database in the module directory is chosen by species automatically; do not pass a database path. The low-level `build_gene_annotation_db(source_path, db_path, ...)` is a developer tool for maintaining the database regularly with software/data releases; it allows a local source and target path when building. The explicit path of `convert_gene_ids(..., db_path=...)` is only for maintenance, development and synthetic tests and is not part of the high-level analysis API. It is not packaged yet; after packaging it will move to package resources.

There are no online updates, cron jobs or automatic downloads. The current database is an OrgDb release snapshot and is not guaranteed to match the reference version used to generate the counts. Entrez, Ensembl and canonical SYMBOL are supported; there is no arbitrary ID conversion or alias expansion, and candidates never merge counts rows. The high level accepts only hsa/human and mmu/mouse. A missing internal database raises an explicit error, with no fallback.

## Synthetic, executable OrgDb-shaped example

```python
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from sctidy.io.object_io import create_sc_object
from sctidy.pp.features import annotate_sc_features
from sctidy.core.gene_annotation_db import build_gene_annotation_db, convert_gene_ids

with TemporaryDirectory() as directory:
    source = Path(directory) / 'fixture.sqlite'
    db = Path(directory) / 'index.sqlite'
    with sqlite3.connect(source) as c:
        c.executescript('''CREATE TABLE metadata(name TEXT,value TEXT);
        CREATE TABLE genes(_id INTEGER,gene_id TEXT);
        CREATE TABLE gene_info(_id INTEGER,gene_name TEXT,symbol TEXT);
        CREATE TABLE ensembl(_id INTEGER,ensembl_id TEXT);''')
        c.executemany('INSERT INTO metadata VALUES (?,?)', [('TAXID','9606'),('DBSCHEMA','HUMAN_DB')])
        c.executemany('INSERT INTO genes VALUES (?,?)', [(1,'101'),(2,'102')])
        c.executemany('INSERT INTO gene_info VALUES (?,?,?)', [(1,'Demo','DEMO'),(2,'Mito','MT-DEMO')])
        c.executemany('INSERT INTO ensembl VALUES (?,?)', [(1,'ENSG000001'),(2,'ENSG000002')])
    build_gene_annotation_db(source, db, species='human', source_version='fixture-1')
    print(convert_gene_ids(['ENSG000001','101','DEMO','missing'], db_path=db, species='human'))
    import pandas as pd
    counts = pd.DataFrame([[2, 1]], index=['cell1'], columns=['ENSG000001','ENSG000002'])
    obj = create_sc_object(counts)
    obj = annotate_sc_features(obj, species='human')
    print(obj.features[['gene_symbol','gene_label','qc_mt']])
```

## Build from locally available OrgDb SQLite

Normal use does not require running the builder. The delivered independent databases are `annotations/hsa.sqlite` and `annotations/mmu.sqlite`. Copy either database to a machine where it is needed; neither R nor the original OrgDb package or source files are required there. Provenance records the source path, which need not exist on the destination machine.

To rebuild, an OrgDb SQLite source is needed locally. The target parent directory must already exist. The following source paths are from the build machine and are only an example; build once, never once per sample:

### Current database source

The active databases at `annotations/hsa.sqlite` and `annotations/mmu.sqlite` were built on 2026-11-27 from `org.Hs.eg.db` 3.24.6 and `org.Mm.eg.db` 3.24.6 (Bioconductor 3.24), the OrgDb release used by the R 4.6.2 oracle environment, so Python symbol mapping and the R oracles read the same annotation release. The OrgDb SQLite files were copied into `annotations/releases/20261127-bioc324/` and converted with `build_gene_annotation_db`; every mapping pair (ENTREZID, ENSEMBL, SYMBOL) matches the source (`all_mapping_pairs_match: true` for both species). The source metadata reports `EGSOURCEDATE` and `ENSOURCEDATE` 2026-Oct22. Mitochondrial symbols keep their prefix (human `MT-` 37 symbols, Entrez 4512 = `MT-CO1`; mouse `mt-` 37). The update report with source and database hashes is `annotations/current-release.json` (copy in the release directory); the previous 3.23 databases and their record are kept there as `*.previous.sqlite` and `previous-current-release.json`.

Compared with the previous 3.23.1/3.23.0 snapshot, human Ensembl pairs drop from 47,792 to 38,549 (9,383 removed, 140 added; 3,134 of the removed IDs remain with another symbol) and the human symbols reachable from an Ensembl ID from 39,386 to 38,517; mouse Ensembl pairs change by 892 removed and 136 added. Entrez and symbol pairs change by a few hundred per species. These are upstream OrgDb changes.

### Why the shipped databases are not the 3.20.0 baseline

The R oracles run in the R 4.6.2 / Bioconductor 3.24 environment, whose OrgDb release is the shipped snapshot. The legacy R environment (Bioconductor 3.20) is kept unchanged and is no longer an oracle. Its OrgDb 3.20.0 sources were also rejected as a snapshot on 2026-11-26: there, mitochondrial genes have symbols without the `MT-`/`mt-` prefix (Entrez 4512 is `COX1` rather than `MT-CO1`; human `MT-` symbols drop from 37 to 0, mouse `mt-` from 37 to 2), and the `qc_mt` flag of [annotate_sc_features](SC_FEATURE_ANNOTATION.md), which matches `^MT-`/`^mt-` on the annotated symbol, would silently give `pct_mt` close to 0.

### Old environment source (3.20.0 reproduction only)

The legacy R environment remains unchanged at R 4.4.3, Bioconductor 3.20, with OrgDb 3.20 packages. Its old source provenance is OrgDb package version 3.20.0; metadata TAXID 9606/10090, schema HUMAN_DB/MOUSE_DB, EGSOURCEDATE 2024-Sep20 and ENSOURCEDATE 2024-May14. The example below documents how to reproduce the old 3.20.0 databases from that environment; it did not create the current databases and is not the recommended procedure for rebuilding the current release. Its output paths match the active paths, so the default `overwrite=False` will reject the existing files; explicitly enabling overwrite would replace the current databases with the old snapshot.

```text
from pathlib import Path
from sctidy.core.gene_annotation_db import build_gene_annotation_db

Path("annotations").mkdir(exist_ok=True)
build_gene_annotation_db('<R library>/org.Hs.eg.db/extdata/org.Hs.eg.sqlite', 'annotations/hsa.sqlite', species='human', source_version='3.20.0')
build_gene_annotation_db('<R library>/org.Mm.eg.db/extdata/org.Mm.eg.sqlite', 'annotations/mmu.sqlite', species='mouse', source_version='3.20.0')
```

Everyday calls do not give a path: `annotate_sc_features(obj, species='human')` (Ensembl version suffixes are stripped before lookup by default). The internal databases in the source directory are updated with software/data releases; they are not updated online automatically.

`convert_gene_ids` returns native DataFrame with `gene_symbol`, preserves repeated queries/candidates and returns NA for misses. Auto checks canonical symbol first, then species-specific Ensembl prefix and numeric Entrez; it does not guess aliases. Explicit `from_type` is available. Version stripping is Ensembl-only, species-scoped, and union-preserves normalization collisions. Exact lookup remains default. Indexed exact/normalized ID columns and parameterized bounded IN batches avoid repeated full-table scans. The reported 44.46 MiB/25.35 MiB sizes and 0.732 s/0.687 s median times for three 30,000-ID queries are measurements of the old OrgDb 3.20.0 snapshot only, not the current databases. Timings measure database lookup only, not object copying, and are not a general performance guarantee. Source is opened read-only; output is an independent minimal mapping database. `annotate_sc_features` records provenance in the existing feature annotation registry and does not store query results or alter feature IDs/counts. High-level annotation uses only the internal SQLite; the low-level explicit path is only for maintenance and testing.

## `map_gene_ids`: converting between SYMBOL / ENSEMBL / ENTREZID / UNIPROT

```python
from sctidy.core.gene_annotation_db import map_gene_ids

m = map_gene_ids(['TP53', 'EGFR'], from_type='SYMBOL', to_type='UNIPROT', species='human')
```

- Every direction goes through the Entrez GeneID. SYMBOL/ENSEMBL/ENTREZID come from the OrgDb 3.24.6 snapshot. UNIPROT uses only reviewed (UniProtKB/Swiss-Prot) entries, taken from the official UniProt release 2026_04 `by_organism/*_idmapping_selected.tab.gz`. Source files, URLs, Last-Modified and sha256 are recorded in `annotations/uniprot_idmapping.sources.json`, and the local copies are in `annotations/releases/20261201-uniprot-2026_04/` (not committed). The two sources have different versions, and a few UniProt GeneIDs are not in OrgDb (human 0, mouse 2); these statistics are written in the snapshot metadata `uniprot_stats`.
- Lookup is exact and case-sensitive. SYMBOL accepts only official symbols, with no alias expansion. ENSEMBL input always has a trailing `.version` removed before lookup; `from_id` keeps the original value.
- The output is a long table with `from_id` and `to_id`, keeping input order and input duplicates; one-to-many gives one row per target. An unmapped ID keeps one row with a missing `to_id`, and one summary `UserWarning` is issued (`bitr` drops them instead).
- Many-to-many control: after going through Entrez, targets are de-duplicated per input ID inside the function, so the number of intermediate Entrez IDs never multiplies the rows. The number of output rows is at most "number of input IDs × number of distinct targets of each".

Avoid many-to-many inflation when merging into other tables:

```python
# Drop duplicate pairs when the input list has duplicate IDs
m = m.drop_duplicates(['from_id', 'to_id'])
# First collapse one-to-many into one cell (same "/" convention as the ORA genes column), so the merge is strictly many-to-one
collapsed = (m.dropna(subset=['to_id']).groupby('from_id', sort=False)['to_id']
              .agg('/'.join).rename('uniprot').reset_index())
table = de_table.merge(collapsed, left_on='gene', right_on='from_id', how='left',
                       validate='many_to_one')   # an unexpected many-to-many raises an error immediately
```

Available only when the database has an `xref` table (`metadata.xref_schema_version = '1'`). The UNIPROT direction also needs `uniprot_path`, `uniprot_reviewed_path` and `uniprot_version` to be passed when building the database; otherwise an error is raised with a hint on how to rebuild.
