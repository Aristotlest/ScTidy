# pySCENIC target edges and local regulon ORA

`sc_regulon_annotation` has exactly two independent DataFrame functions, without an AnnData facade or result/config framework:

```python
read_pyscenic_regulons(path, *, format='ctx', max_file_bytes=67108864,
    max_field_bytes=4194304, max_ast_nodes=200000, max_ast_depth=16, max_edges=1000000)
annotate_pyscenic_regulons(targets, *, gene_sets, background, regulon_names=None,
    min_target_genes=5, min_gene_set_size=10, max_gene_set_size=500)
```

## Complete in-memory example

```python
import pandas as pd
from sctidy.regulon.annotation import annotate_pyscenic_regulons

targets = pd.DataFrame({
    'regulon': ['TF(+)', 'TF(+)', 'TF(+)', 'TF(-)', 'TF(-)'],
    'target': ['b', 'a', 'b', 'b', 'a'],
})
local_sets = {'hit': ['a', 'b'], 'mixed': ['a', 'c'], 'zero': ['d', 'e']}
tested_background = ['a', 'b', 'c', 'd', 'e']
annotation = annotate_pyscenic_regulons(
    targets, gene_sets=local_sets, background=tested_background,
    min_target_genes=1, min_gene_set_size=2, max_gene_set_size=2,
)
annotation
```

The explicit minimum of 1 is for this tiny example; the public default is 5 unique target IDs. Both signed regulons independently return terms in insertion order: p=(0.1,0.7,1), padj=(0.3,1,1). Duplicate edges do not inflate query_size=2; hit genes retain first-seen order `('b','a')`. The complete pure-compute [notebook](../examples/regulon_annotation_workflow.ipynb) has no reader side effects. In trusted pipeline code the same call is `targets >>> annotate_pyscenic_regulons(gene_sets=local_sets, background=tested_background, min_target_genes=1, min_gene_set_size=2, max_gene_set_size=2)`; use the existing pipeline compiler or explicitly enable the interactive extension first.

## Explicit local CSV reader

The caller must supply an existing local file, not URL, bytes, None, file object or StringIO. Reading is read-only, uses UTF-8-sig (BOM accepted), and never guesses a format from suffix/content. The following is **illustrative non-runnable path syntax**, not part of the executable example:

```text
edges = read_pyscenic_regulons('/caller/chosen/regulons.csv', format='ctx')
```

- `ctx`: exactly two column-header records and a third index-name record. Index positions in the first two records are empty; all remaining top-level fields are `Enrichment`; second-level fields are nonblank and unique, including exactly one Context and TargetGenes. Third record begins `TF,MotifID`, with every other cell empty. Example header records: `,,Enrichment,Enrichment` / `,,Context,TargetGenes` / `TF,MotifID,,`. Other unique Enrichment scalar fields are ignored. No searching for later TF rows or fallback.
- `ctx_flat`: explicit single unique header containing TF,Context,TargetGenes; MotifID optional.
- `flat`: explicit single unique header containing TF,target; importance and MotifID optional. TF is already the complete regulon key, signed/extended or otherwise; never append (+), strip suffixes or invent an alias. Missing importance column yields float NaN; a provided blank, NaN or infinite importance is invalid.
- Every data record has exactly the header width. No blank-record skipping. Missing MotifID column yields None; **provided empty/whitespace MotifID is rejected**, otherwise its original string is retained.

ctx TF must be an unsigned basename: terminal (+)/(-) is rejected as ambiguous; use flat for complete keys. Sign is `-` if Context includes exact `repressing` (even with activating), otherwise `+`, including empty context. Weight never determines sign. IDs are nonblank strings and are not stripped, case-converted or cast. Literal NA, 001, Unicode and surrounding nonblank whitespace are preserved.

### Restricted literal syntax and resource bounds

TargetGenes is a nonempty list/tuple of two-element list/tuple pairs: `(nonblank string gene, finite numeric literal)`. Int/float literals and one unary +/- are accepted; bool is not numeric here. Exactly `np.float32(numeric_literal)` / `np.float64(numeric_literal)` may be syntactically unwrapped, **without calling numpy**. Negative finite weights and zero are preserved. Nested wrappers, names NaN/Inf, overflow (including 1e309/huge integers), arithmetic, subscripts, comprehensions, starred entries and other calls/attributes are rejected. Empty TargetGenes []/() is rejected because an edge table cannot represent its zero-edge regulon; header-only CSV legitimately returns typed empty.

Context accepts a set literal or exact set/frozenset with zero arguments or one list/tuple/set of nonblank string literals and no kwargs. Its immutable output is a sorted unique tuple. Nested containers/non-string entries, comprehensions and other calls are rejected. No AST call executes; no eval/exec/pickle/pySCENIC loader is used. This independently written restricted parser uses source schemas as conceptual references, not copied GPL loader code.

All five budgets are positive Python integers, excluding bool, and validated before file reads. File stat is checked before opening; physical-line allocation and cumulative raw-byte reads are bounded. Decoded field UTF-8 bytes are checked, including ignored columns. Before ast.parse, tokenize brackets limit nesting while ignoring strings; iterative traversal then bounds AST nodes and depth (including Expression and operator/context nodes). Expanded edge budget counts all duplicates. Exceeding a budget raises, never truncates. Literal syntax/resource errors identify logical record and field, not the payload. These bounds mitigate resource exposure; **AST parsing is not a complete hostile-input sandbox**.

The reader never changes process-global `csv.field_size_limit()`. If that existing character limit is more restrictive than max_field_bytes, CSV parsing fails conservatively with an explicit explanation; byte budgets do not override it. The validation evidence records the actual interpreter limit. This is also a potential limit for non-ASCII fields because character and UTF-8-byte counts differ.

### Fixed edge schema

`regulon, tf, target, weight, context, motif_id, source_row, target_position`

All string/provenance columns are object, weight float64, and both positions int64. Context is tuple[str,...], motif_id str or None. source_row counts **logical data records**, 1-based, not physical lines; target_position counts pairs within each record, 1-based (flat always 1). Every occurrence survives in input order, including duplicate target/weight/motif/context edges. No dict-by-TF overwrite, max weight or reader-side union. Multiple contexts/motifs with the same TF/sign are united only for annotation membership, not collapsed in the reader. This does not reconstruct a weighted ctxcore regulon object.

## Annotation validation and scientific meaning

Input is a DataFrame with unique column names, minimally regulon,target, both nonblank strings. Extra columns (including weights) and attrs do not participate or propagate. Selected scalar strings are materialized independently; no full-table deepcopy or arbitrary metadata copy. Output edits do not change input.

`gene_sets` must be a nonempty explicit local Mapping with nonblank string term keys and iterable exact-string members; empty member lists are legal. `background` is an explicit nonempty iterable of exact-string IDs. Strings, bytes, None, mappings and DataFrames are not ID sequences. Single-use iterables are materialized once and deduplicated for reuse. All targets, including nonselected and below-minimum regulons, must be inside background: outside IDs raise, never silently intersect/drop. All inputs and positive non-bool size parameters validate even for empty selections/inputs; max_size must be >= min_size.

`regulon_names=None` uses first-seen keys; an explicit iterable selects exact keys in request order, deduplicated. Partial unknown selections fail. [] returns typed empty, not a fabricated regulon. Bare TF, TF(+), TF(-), and extended names are never aliases. Unique targets retain first occurrence order; TF itself is not implicitly added. n_target_edges counts occurrences; n_targets counts unique IDs. Default min_target_genes=5 applies to unique IDs.

For eligible queries the function calls the actual existing `overrepresentation.enrich_gene_sets`, without a new statistics resolver or hypergeometric/BH implementation. Term members intersect background and deduplicate **before** min_size/max_size; these are term-size bounds, not query-size cutoffs. All size-eligible terms, including zero overlap, are retained and BH-adjusted **within each regulon's entire passed mapping**. Multiple collections mixed into one mapping share that family; namespace term keys explicitly. Separate calls create separate families and must be disclosed. This is not cross-regulon/global FDR. Backend errors propagate; no top3/significance filter, online GO/KEGG, ID conversion, species/case/Ensembl-version inference or R/OrgDb.

The caller is responsible for a scientifically justified tested-gene universe and a consistent ID namespace across query, sets and background. If mapping is required, do it separately and explicitly; preserve ambiguity and unmapped candidates, and disclose changes to query/universe/hypotheses. This API neither selects the first mapping nor joins multiple candidates into a fake ID.

### One output schema and untested placeholders

`regulon, n_target_edges, n_targets, n_terms_tested, eligibility_reason, term_id, overlap, query_size, gene_set_size, background_size, p_value, fdr, genes`

All seven counts use nullable Int64; p_value/fdr float64; other columns object. This full schema also holds for typed empty output.

- Normal term rows have eligibility_reason=None and actual unchanged backend values; genes is an immutable tuple in first-seen query order. n_terms_tested is the family size. A tested zero-overlap row legitimately has overlap=0, pvalue=padj=1 and genes=().
- A small regulon has one placeholder with reason `below_min_target_genes`; a backend with no eligible terms has one with `no_size_eligible_terms`. Both have n_terms_tested=0, term/genes=None, all four backend counts NA and both p-values NaN, **not fabricated p=1**. n_target_edges/n_targets remain real counts.
- Valid no-edge input / empty selection returns typed empty, not an unknown/fake regulon. Unrepresented zero-edge regulons remain in the caller's candidate table rather than acquiring a fake gene.

Output order is first-seen/requested regulon × actual backend term insertion order, not sorted by p or term. This is an independent annotation long table. It does not modify candidate/evidenceTier or directly one-to-many join term rows into those tables. For display, explicitly summarize to one row per regulon before a cardinality-checked candidate-preserving left join. No terms or low target count does not imply a lower evidence tier.

## clusterProfiler-compatible port of the R function

`annotate_pyscenic_regulons_go_kegg(regulons, *, regulon_names=None, species='human', enrichment_type=('GO_BP', 'KEGG'), p_value_cutoff=0.05, q_value_cutoff=0.2, top_n_terms=3, min_target_genes=5, gene_id_type='SYMBOL', apply_cutoffs=True)` reproduces the R script `annotate_pyscenic_regulons.R` with `regulon_list` input. It complements, and does not replace, the explicit-background API above.

- Input: a Mapping `regulon -> target IDs` (R `regulon_list`; `n_targets` and `min_target_genes` use the raw list length, as R `length()`), or the `read_pyscenic_regulons` edge table, whose targets are unioned per regulon in occurrence order (as the R ctx reader). For flat tables, a `TF(+)` request may alias an unambiguous bare TF; `TF(-)` is never inferred. Unknown names warn; none matched raises; an empty `regulon_names` returns typed empty output.
- GO (`GO_BP`/`GO_MF`/`GO_CC`): clusterProfiler 4.22 `enrichGO(keyType = gene_id_type, readable = TRUE)` with the default annotated universe, size 10..500 and BH, on the OrgDb 3.24.6 / GO.db 3.24.0 GOALL snapshot (Entrez sets). SYMBOL/ENSEMBL targets are mapped to Entrez IDs with `annotations/go_3.24_keys.sqlite` (OrgDb 3.24.6 ENTREZID–SYMBOL/ENSEMBL pairs in OrgDb row order, which equals R `map_keytype_to_entrez` order for every key; build: `benchmarks/regulon_ora/build_go_keys.py`). If every target maps, enrichGO recurses on the Entrez IDs and `setReadable` labels each hit with its symbol. If some do not, clusterProfiler builds a hybrid Entrez/native key space; its native part is empty (no OrgDb 3.24.6 SYMBOL or ENSEMBL key lacks an Entrez ID), so the statistics equal the Entrez ones, and `restore_hybrid_result` labels each hit through the first OrgDb key of its Entrez ID (then `EXTID2NAME` to SYMBOL) and de-duplicates the labels per term. `BgRatio` therefore counts annotated Entrez IDs in every key type.
- KEGG: `bitr` to ENTREZID with OrgDb 3.24.6 (the unmapped share is warned as R `bitr` does; an all-invalid key set makes `select()` fail, which R's `tryCatch` turns into no result), then live KEGG REST with `enrichKEGG`'s default `keyType = "kegg"`: pathway members are KEGG gene IDs (`link/<org>/pathway`, no `conv/ncbi-geneid` step, unlike `run_overrepresentation_analysis`, whose R wrapper passes `keyType = "ncbi-geneid"`). For hsa/mmu these are Entrez IDs, but genes without a conversion entry stay in the universe (mouse KEGG gene 15101 on 2026-11-30). Gene IDs stay ENTREZID, as in R. The table gains `append_kegg_category`'s leading `category`/`subcategory` columns from the live KEGG BRITE hierarchy br08901 (clusterProfiler 4.22 downloads a table derived from it from the YuLab server; scTidy ships no KEGG data). R's `tryCatch` turns download failures into silent "no enrichment"; Python raises instead.
- Cutoffs: the current R script takes `top_n_terms` from `as.data.frame(enrich)`, so `p_value_cutoff`/`q_value_cutoff` filter the terms first; `apply_cutoffs=True` (default) applies enrichit `get_enriched` (the `as.data.frame` filter: p and BH ≤ `p_value_cutoff`, then q ≤ `q_value_cutoff` row-wise, rows whose q-value is NA bypassing it with R's warning) before `top_n_terms`. `apply_cutoffs=False` reproduces the previous R behaviour, where enrichit 0.2.7 `ora_gson` stored the **unfiltered** table in `@result` and the cutoffs had no effect.
- Output: `regulon_annotation` (`regulon, enrichment_type, term_id, term_description, gene_ratio, bg_ratio, p_value, adjusted_p_value, genes`; per type, per regulon, the `top_n_terms` smallest p, ties in term-ID order); `regulon_summary` (`dplyr` C-locale `group_by` + `pivot_wider`: one row per annotated regulon, `top_<type>` joined by `"; "`, missing types None); `full_results[type][regulon]` holds each full clusterProfiler-style table with the ORA public column names (`term_id`, `term_description`, `gene_ratio`, `bg_ratio`, `genes`, `overlap`, `gene_set_size`, `query_size`, `background_size`; see OVERREPRESENTATION.md); the R oracle maps them back to clusterProfiler names before comparing. With no enrichment, the summary lists all eligible regulons with `n_targets` (R returns a zero-column annotation; Python returns the typed empty schema).

R oracle (`benchmarks/regulon_ora/exporter.R`; R 4.6.2, clusterProfiler 4.22.0, enrichit 0.2.7, OrgDb 3.24.6, GO.db 3.24.0; synthetic regulons of real gene names, no research data). Committed GO fixtures (`exporter.R ... go`, no network), six cases (mouse BP/MF/CC; loose cutoffs with `regulon_names`, `top_n_terms=5`, `min_target_genes=10`; human BP/CC; mouse ENTREZID; mouse ENSEMBL; mouse ENSEMBL with one unmapped ID, i.e. the hybrid key space) match R exactly for all string columns, warnings, summaries and the column set and row order of every `full_results` table (6,960 `@result` rows); the largest relative error over pvalue/p_adjust/qvalue is 1.2e-13 and RichFactor/FoldEnrichment/oddsRatio/zScore are identical. Tests: `tests/regulon/test_regulon_clusterprofiler_oracle.py` (offline KEGG paths there use a synthetic pathway table). KEGG is compared only by the opt-in online test `tests/stats/test_kegg_online_oracle.py` (`SCTIDY_RUN_NETWORK_TESTS=1`): `exporter.R ... kegg` runs the same six cases with KEGG only against live downloads, and Python downloads live KEGG in the same run; categories are compared where R's YuLab table has the map number.

## Source differences and scope

Conceptual source: the R script `annotate_pyscenic_regulons.R`. Unlike its permissive header search, stripped IDs, limited TF aliases, implicit GO/KEGG universes/mapping and top3 summaries, this API uses strict explicit formats, exact keys, mandatory tested background, strict outside-universe failures and full backend BH families. Minimum targets counts unique membership; multiple contexts of the same sign unite for ORA while all weighted occurrences survive parsing. It does not claim full weighted-regulon/R enrichment equivalence. Existing AUC/HC/PT/evidence modules are unchanged. No training, GRN, condition/enet, plots, autosave, network, optional model import, environment change or real-data analysis is included. Synthetic verification is not biological validation.
