# Feature Annotation (basic workflow item 2)

`annotate_sc_features(data, *, species, from_type='auto', strip_ensembl_version=True, qc_feature_sets=None, overwrite=False, inplace=False)` uses only the internal SQLite database shipped with the source. species must be `hsa`/`human` or `mmu`/`mouse`. The original `var_names` are the IDs; nothing is inferred from other columns, IDs are not renamed, and there are no online updates. The old GTF, DataFrame, symbol-column and explicit database path parameters were removed; passing them makes Python raise `TypeError`.

Plain AnnData input returns an independent AnnData by default; sctidy_object input returns an independent wrapper by default. `inplace=True` updates in place and returns the same input. Only `gene_symbol/gene_label/qc_mt/qc_ribo/qc_hb` of the main `var` and the latest provenance are updated; counts, layers, raw (including raw.var), obs, obsm/obsp, feature IDs and their order are unchanged. The database is at `annotations/hsa.sqlite` or `mmu.sqlite` in the module directory, independent of cwd. If it is missing, an explicit `FileNotFoundError` is raised, with no fallback. Queries only read SQLite; R is not called, and there is no network access or download.

The low-level `convert_gene_ids` supports ENSEMBL, ENTREZID and the canonical SYMBOL of the current database. auto first tries canonical SYMBOL, then Ensembl IDs that match the species format or numeric Entrez IDs; there is no arbitrary ID or alias expansion. `strip_ensembl_version=True` (default) queries the normalized index only for Ensembl gene IDs that match the species, and does not change the original ID: `ENSG00000129824.16` is looked up as `ENSG00000129824`. `strip_ensembl_version=False` restores exact versioned matching. Colliding candidates are kept in database order and de-duplicated. When a feature has exactly one distinct candidate, `gene_symbol` is that SYMBOL; with several candidates it is NA. For unmapped features `gene_label` is the original ID; for ambiguous ones it is `oldID_A;oldID_B`; if the SYMBOL is already used by another current feature, the label is `oldID_SYMBOL`; all other labels are the SYMBOL. labels are not used for QC.

## Connecting to markers and plot labels

The original `var_names` are always used for expression matching, computation and as the `feature` primary key of marker results. `gene_symbol` is an annotation and `gene_label` is display text; neither replaces the ID. `find_all_markers(..., gene_symbol_column='gene_symbol')` only uses the existing symbol annotation explicitly (with `method='scanpy'`, QC names are matched by symbol; both methods add a `gene_symbol` column). It still requires a natural log1p source; its raw source must match the main feature axis and cannot be used with an independent raw axis.

`sc_dotplot.prepare_seurat_dotplot` and `visualization.plot_feature` can be given `feature_label='gene_label'` (or another string column) explicitly; the default `None` keeps showing the original IDs. Labels are read from the `var` of the selected source: X/layer use the main var, and raw uses raw.var; labels from the main axis are never used to fill raw. A missing column raises an explicit error. Missing/blank values fall back to the original ID, and non-string non-missing values are rejected. Duplicate display text within the current request gets ` [original ID]` appended to tell positions apart; expression or plot points are not merged, and the column is not written back. Chinese text is kept as is; the glyphs actually shown depend on the font the caller chooses, and the global font is not changed automatically.

Currently only the three plotting entry points above are covered; clustree plots show clusters rather than features and were not changed. Other plots do not imply support for this parameter. The existing annotation collision protection is unchanged: there is no automatic annotation, no species guessing and no overwriting of user columns. An independent raw axis can be used in these expression plots, but the caller must prepare its own raw.var annotation explicitly; high-level annotation still updates only the main var.

Short linear tutorial: [feature_labels_linear.py](../examples/feature_labels_linear.py). It uses synthetic sparse counts → an explicit internal human SQLite query → QC → an explicit log1p layer → exploratory markers → actual plotnine rendering, and asserts that the original IDs, counts and original metadata are kept. No plots or data are saved. This is not differential inference at the level of biological replicates.

## Complete synthetic workflow

The code below uses the internal human SQLite database shipped with the source directly and needs no path parameter; the counts are fully synthetic, and no h5ad is read or written.

```python
import pandas as pd
from sctidy.object_io import create_sc_object
from sctidy.sc_features import annotate_sc_features

counts = pd.DataFrame(
    [[3, 2, 1], [0, 1, 0]],
    index=['cell-1', 'cell-2'],
    columns=['ENSG00000141510', 'ENSG00000198727', 'ENSG_NOT_IN_DATABASE'],
)
obj = create_sc_object(counts)
annotated = annotate_sc_features(obj, species='human')
print(annotated.features[['gene_symbol', 'gene_label', 'qc_mt', 'qc_ribo', 'qc_hb']])
```

`ENSG00000141510` is looked up as TP53; the unknown ID keeps its original ID as label and an NA symbol. The wrapper method `sctidy_object.annotate_sc_features` calls the same implementation.

QC flags are float64: 1.0 is a hit, 0.0 means there is a unique symbol that does not hit, and NA means unmapped. A custom feature-ID set takes precedence and is matched exactly by original ID; an empty set means all zero, and different sets may overlap. The human/mouse rules are strictly case-sensitive; they are symbol heuristics, not proof of biotype or reference genome. The rules and the database source version are written to the registry.

In-place writes on views, and backed and lazy inputs, are rejected. `overwrite=False` rejects as soon as any output column or existing record is found. In-place mode first completes ordinary validation, the internal database query and output preparation, and then commits. Invalid input parameters (including species) fail before the database is read. The caller may save the results; this API does not save files.

See [API_REFERENCE.md](API_REFERENCE.md), [OBJECT_IMPORT.md](OBJECT_IMPORT.md), [SC_INPUT_CHECK.md](SC_INPUT_CHECK.md) and [GENE_ANNOTATION_DB.md](GENE_ANNOTATION_DB.md).

## Details of rules and input constraints

Rule version `symbol-heuristics-2`. species accepts `human`/`hsa` or `mouse`/`mmu`; QC uses human/mouse internally. The regular expressions are strictly case-sensitive: human mt `^MT-`, ribo `^(?:RP[SL][0-9]+(?:A(?:L)?|B|C|D)?|RPLP[0-2]|RPSA)$`; mouse mt `^mt-`, ribo `^(?:Rp[sl][0-9]+(?:a(?:l)?|b|c|d)?|Rplp[0-2]|Rpsa)$`. These are symbol heuristics, not authoritative biotype annotation.

Human Hb list: HBA1, HBA2, HBB, HBD, HBE1, HBG1, HBG2, HBM, HBQ1, HBZ. Mouse: Hba-a1, Hba-a2, Hbb-bs, Hbb-bt, Hbb-b1, Hbb-b2, Hbb-y, Hbb-bh1, Hbb-bh2, Hbz, Hba-x, Hbq1. The lists are not guaranteed to be complete.

`qc_feature_sets` must be a dict whose keys are only mt/ribo/hb and whose values are sequences of unique, non-missing, non-blank string IDs (not a single string). Unknown IDs are rejected, and different sets may overlap. A custom set does not trigger deletion, renaming or implicit symbol filling. `overwrite/inplace/strip_ensembl_version` must be Python bool. The registry root and this record must be dicts. Overwriting replaces only the five output columns and this record, keeps the other registry/schema/source/defaults/unknown keys, and does not invent a counts source. The usual pre-checks, the SQLite query, and building labels and QC all happen before the inplace commit.

The default copy isolates ordinary nested uns through AnnData.copy, and uses the existing metadata helper to isolate ordinary nested objects in obs/var/raw.var; there is no promise of isolation for arbitrary custom objects. The output gene_symbol is object strings with np.nan, and flags are all float64. The AnnData h5ad writer may turn string columns into categorical; reading back keeps the values and missing values.
