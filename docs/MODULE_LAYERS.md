# Module layers

scTidy modules are grouped in five layers. A module may import from its own layer or a lower one; `tests/test_module_layers.py` checks this on the source (AST) and also rejects top-level import cycles.

| Rank | Layer | Contents |
| --- | --- | --- |
| 0 | core | `sctidy_object` / `sctidy_dict`, prepared plot data (`plot_data`), tidy tables and verbs, `single_cell` accessors and checks, private helpers shared by several domains (argument checks `_checks`, AnnData helpers `_adata_utils`, facet and group order `_facets`), object and session IO, history and native AnnData/Scanpy edits (`_native`), workflow profiles (`_workflow`), step records as tables (`records`), parameter tables (`function_params`), type variables for editors (`_typing`) and pipelines, gene annotation, shared R numerics (`_r_stats`, `_r_random`, ...) |
| 1 | analysis | platform-independent statistics: bulk / pseudobulk DE, GSEA, ORA, GSVA, glmGamPoi and SCTransform models, sample-level analysis |
| 1 | plotting | platform-independent figures (`visualization`, GSEA and time-course plots, expression violins); may use analysis, not the reverse |
| 2 | sc | single-cell workflows (every module not listed in another layer) |
| 3 | spatial | spatial readers, FASTQ, SCT, neighbourhoods, niches, deconvolution and spatial plots |

The module lists live in the test file; a new module is single cell until it is listed elsewhere.

## Allowed upward imports

Only function-level (lazy) imports may point upward, and only for these dispatchers:

- `sc_tidy_object`, `sc_tidy_dict`: methods of the object shared by single cell and spatial.
- `object_io -> sc_qc`, `object_io -> spatial_io`: QC metrics at load time and the unified read entry.
- `fastq_workflow -> spatial_fastq`, `fastq_workflow -> spatial_io`: the unified FASTQ entry.

Any other upward use means a helper sits in the wrong layer: move it down verbatim and re-export it from the old module (see "Module layers and shared helpers" in [API_PARAMETER_DECISIONS.md](API_PARAMETER_DECISIONS.md)).
