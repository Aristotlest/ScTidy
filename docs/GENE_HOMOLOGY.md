# Offline MGI human–mouse gene conversion

```python
from sctidy.core.gene_annotation_db import convert_gene_ids

mouse = convert_gene_ids(['7157', 'ENSG00000141510', 'TP53'],
                         species='human', target_species='mouse')
human = convert_gene_ids(['22059', 'ENSMUSG00000059552', 'Trp53'],
                         species='mouse', target_species='human')
print(mouse)
print(human)
```

`species` always identifies the input (`'human'` or `'mouse'`). `target_species` is `None` or the other species (`'human'`/`'mouse'`); a target equal to `species` raises. `None` preserves the native candidate DataFrame, duplicate index, numeric/content behavior and attrs, and never opens an orthology database. Supplying `orthology_db_path` with `None` is an error. The public API is `convert_gene_ids`; the former query name has no compatibility alias.

The default databases resolve relative to the module, not cwd: `annotations/hsa.sqlite`, `annotations/mmu.sqlite`, and `annotations/mgi_homology.sqlite`. The first two remain annotation inputs. Explicit `db_path` and `orthology_db_path` support maintenance and tests. Queries are read-only, indexed, parameterized, chunked and offline. No dependency installation or R is required.

## Scientific interpretation

The delivered MGI snapshot is the current **Alliance homology class** report, not independent HGNC or HomoloGene evidence. Each returned edge is a source-member × opposite-taxon-member combination within a class. `relationship_cardinality` describes actual stable member counts in that class and direction; `one_to_one` is not a separately certified evolutionary pair. Every class edge and input occurrence is retained; output is not suitable for naive one-row-per-feature matrix renaming. The converter never changes AnnData, counts, feature IDs or QC species. `annotate_sc_features` explicitly uses same-species conversion only.

Cross-species `gene_symbol` is the **target** symbol; `source_gene_symbol` is native. `source_gene_id` / `target_gene_id` are taxon-qualified stable composite identities, using human Entrez and mouse MGI+Entrez (or MGI when Entrez is unavailable). They are not case-normalized symbols. Explicit Entrez and mouse Ensembl use official crossreferences, so current MGI genes absent from the annotation snapshot remain resolvable. SYMBOL uses exact MGI spelling, never uppercase guesses or aliases. Auto prioritizes exact canonical SYMBOL before species-shaped Ensembl and numeric Entrez.

The existing annotation snapshot stores SYMBOL candidates but **does not store a stable Entrez crosswalk**. Human Ensembl therefore bridges all exact native SYMBOL candidates to MGI stable entries; ambiguous candidates remain separate edges, never first-picked. Mouse Ensembl first uses HGNC_AllianceHomology's direct Ensembl→MGI bridge; native exact SYMBOL candidates are the documented fallback. Versions are stripped only when explicitly requested and only for matching species Ensembl gene IDs. Annotation-only native candidates are retained with missing targets even alongside mapped candidates.

`mapping_status` is `mapped`, `source_unresolved`, or `resolved_no_homolog`. The last means the source is known to either input annotation or MGI, but no opposite-taxon member exists in this snapshot; it does not prove absence of biological homology. Missing targets are real NA, never echoed input or invented target symbols. A source known only to annotation can have no stable MGI ID; that missing stable ID is not fabricated.

Official reports contain duplicate member records and some non-bijective Entrez/MGI associations. Identity-consistent repeated class members are deduplicated by stable composite key, not SYMBOL. Two Slc35f3 Entrez records share MGI:2444426 and are retained. HGNC crossreferences can use a replaced Entrez distinct from the class report (e.g. Fam107b, Lcorl, Tnip3); the exact MGI identity bridges that Entrez and Ensembl to class members. All MGI-linked members are retained for Ensembl rather than silently choosing one. Conflicting symbols for the same stable identity fail validation.

HGNC identifiers are link metadata only. `HMD_HumanPhenotype.rpt` is stored as a separate deduplicated `phenotypes` table (human Entrez, mouse MGI, symbols, MPID). It does not multiply conversion rows, is not the complete HMDC disease resource, and supports no disease equivalence or disease filtering claim. No old HomoloGene data are downloaded or presented as current evidence.

Executable delivered-database conversion plus synthetic native-species QC example: `python scripts/mgi_conversion_example.py`.

## Reproducible local build

```python
from pathlib import Path
from sctidy.core.gene_annotation_db import build_gene_homology_db

source = Path('/path/to/mgi-reports')
build_gene_homology_db(
    source / 'HOM_MouseHumanSequence.rpt',
    source / 'HGNC_AllianceHomology.rpt',
    source / 'HMD_HumanPhenotype.rpt',
    '/path/to/new-mgi.sqlite',
    manifest_path=source / 'manifest.json', overwrite=False,
)
```

All arguments are explicit local paths; target parent must already exist. No hidden download occurs. The manifest must contain exactly one matching record per official filename with URL, HTTP status, bytes, SHA256, actual last-modified and download time. Current bytes are rehashed before parsing. Report headers, widths, required fields, taxids and stable identity consistency are validated. HGNC's single trailing empty field and HMD's headerless trailing empty field are explicitly supported. Only empty or literal `null` fields in report contexts are missing; arbitrary user IDs such as `NA` are not globally rewritten.

Builds use a temporary sibling SQLite, foreign keys, primary keys, indexes, count/integrity checks and atomic replacement. Failure preserves inputs and any existing target. `overwrite` must be bool and defaults to false. Only selected identifiers and phenotype MPIDs are stored, not sequences or coordinate payloads.

The SQLite `metadata` table records schema version 1, taxids 9606/10090, source origin, exact report manifest records and table counts; no release number is invented. Report last-modified is 2026-11-02 and downloads are 2026-11-05 UTC; these are report snapshot metadata, not a fabricated release. Cross-species DataFrame attrs preserve annotation source metadata and add MGI source metadata plus edge/bridge interpretation. The destination annotation database is not read because targets come directly from MGI. `annotations/mgi_homology.sources.json` mirrors the embedded source records for inspection. Raw reports are externally archived and need not ship with the project.

Actual regression command:

```sh
env -u PYTHONPATH PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python -B -m pytest -q tests/core/test_gene_annotation_db.py tests/core/test_gene_homology.py tests/pp/test_sc_features.py tests/test_validation_tools.py
```

Synthetic fixtures cover one-to-one, one-to-many, many-to-many, duplicate occurrences, ambiguous snapshot candidates, missing source vs missing homolog, direct current MGI IDs, both directions, options, tampering and atomic failure. Delivered SQLite tests query real TP53/Trp53 Entrez and Ensembl identifiers and compare an actual multi-mapping class against SQL member combinations.
