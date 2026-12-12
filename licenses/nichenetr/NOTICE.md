# nichenetr-derived NicheNet analysis

`sctidy/sc_nichenet.py` is a native Python port of the NicheNet analysis functions of
nichenetr; `sctidy/nichenet_prior.py` and `sctidy/_rds_reader.py` are newly written
(prior download/conversion and a pure-Python `.rds` reader) and contain no nichenetr code.
No R runtime is used.

- Upstream: nichenetr 2.2.1.1, https://github.com/saeyslab/nichenetr, commit `66f90d5`
  (authors Robin Browaeys, Chananchida Sang-aram). Method: Browaeys R, Saelens W, Saeys Y.
  NicheNet: modeling intercellular communication by linking ligands to target genes.
  Nat Methods 17, 159-162 (2020), doi:10.1038/s41592-019-0667-5.
- Upstream licence: `License: GPL-3` (upstream DESCRIPTION reproduced as
  `UPSTREAM-DESCRIPTION`). The full GNU GPL version 3 text is in `COPYING`.
- The derived module is distributed under GPL version 3 terms. R's `GPL-3` field does not
  by itself grant "or later" permission, so `communication/nichenet.py` is treated as GPL-3.0-only
  inside the GPL-3.0-or-later scTidy distribution.
- Behaviour of ROCR 1.0-12 (`prediction`/`performance`, GPL (>= 2)) and caTools 1.18.4
  (`trapz`, GPL-3), as called by nichenetr, is reproduced; the Seurat 6.0.0 `FindMarkers`
  wilcox path reuses the port in `sctidy/sc_markers.py` (MIT, see `licenses/seurat/`),
  and `hclust`/`dist` reuse `sctidy/_r_hclust.py` (R stats).
- The NicheNet v2 prior models (Zenodo, doi:10.5281/zenodo.7074291, CC-BY 4.0) are not
  distributed with scTidy; users download them with `download_nichenet_prior`.

Ported (SHA-256 of the upstream files at commit `66f90d5`):

| Upstream file | SHA-256 | Ported functions |
| --- | --- | --- |
| `DESCRIPTION` | `3ab4724d58d2e83eed21a0c01f77f5a6fef23388949d98f861cc9a87c4de59a4` | (version, licence) |
| `R/application_prediction.R` | `a3636b54bc58200924d4798f0398d5cbbcc37b1ac17e931aa61f900acfe85c7f` | `predict_ligand_activities` (single ligand), `get_weighted_ligand_target_links`, `prepare_ligand_target_visualization`, `get_weighted_ligand_receptor_links`, `get_expressed_genes`, `nichenet_seuratobj_aggregate`, `get_lfc_celltype` |
| `R/prioritization.R` | `bb71dfb3143245a706142dd0fedb1912ea43cfb5370e200c3509bc6540cef48b` | `generate_info_tables`, `generate_prioritization_tables`, `process_table_to_ic`, `calculate_de` |
| `R/supporting_functions.R` | `8bbe379e4880ffd51b8fe29052b5ecbef254e17e42678e71817f37cd7a31389b` | `classification_evaluation_continuous_pred` (reported metrics only) |
| `R/evaluate_model_target_prediction.R` | `e120bc6cf97e9cf5ca9cb863522be6b5ab03d226f5c2175d25e314727b1aa2cb` | `evaluate_target_prediction` (as used by `predict_ligand_activities`) |
| `R/differential_nichenet.R` | `8cdd4d6e8f3041c4ed56f85d0cd77a05613323ab327874d88f979a27d098724e` | `scale_quantile_adapted` |
| `R/utils.R` | `e733e7516caf2e1c8cc2f4dd826d2cd85498acdd154e8ca6758dc9d221a414ef` | `scaling_zscore` |
| `R/application_visualization.R` | `f5f407d6e1e8afea27e0ed4fb90db37bf2b8c48a89542785e9b0bc807dcbb00b` | `make_heatmap_ggplot` (plotnine) |

Modifications (details in `docs/NICHENET.md`):

- AnnData/sctidy_object input with an explicitly registered log1p source instead of a
  Seurat object; the prior is loaded from a converted HDF5 cache with a species check.
- Output labels are not passed through `make.names`.
- `geneset = 'down'` selects `avg_log2FC <= -lfc_cutoff` (upstream compares with
  `+lfc_cutoff`).
- Non-finite ligand-target values and lr-network genes absent from the data raise errors.
- `nichenet_seuratobj_aggregate` plots (combined, dotplot, LFC, AUPR) are not produced;
  only the ligand-target heatmap is provided as a separate function, with the x axis at the
  bottom.
- Additional returned tables (sender/receiver DE, ligand LFC matrix, inputs, provenance).

Oracle: `tests/communication/test_sc_nichenet_r_oracle.py` runs nichenetr 2.2.1.1 with Seurat 6.0.0 on
synthetic inputs (opt-in, absolute tolerance 1e-10). This notice is not a legal opinion.
