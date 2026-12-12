# Native NicheNet port

`sctidy.communication.nichenet` is a pure Python port of nichenetr 2.2.1.1 (GitHub `saeyslab/nichenetr`, commit `66f90d5`, GPL-3).
`sctidy.communication.nichenet_prior` fetches and converts the NicheNet v2 prior model once.
`sctidy.io._rds_reader` is a read-only pure Python `.rds` parser (XDR v2/v3, gzip; R is not needed).
R is not called at runtime; R is used only as a test oracle.

## Prior model (not distributed with the package)

The prior comes from Zenodo record 7074291 (DOI `10.5281/zenodo.7074291`, CC-BY 4.0). scTidy does not package
or redistribute these files, and does not put the converted results into the wheel or test fixtures.

```python
from sctidy.communication.nichenet_prior import download_nichenet_prior, load_nichenet_prior

# one-time: download from Zenodo (HTTPS, explicit timeouts), check MD5, convert
manifest = download_nichenet_prior(species="human")            # or species="mouse"
# or convert local copies of the three published .rds files (no network)
manifest = download_nichenet_prior(species="human", source_dir="path/to/zenodo_files")

prior = load_nichenet_prior(species="human")
prior["ligand_target_matrix"]          # DataFrame, genes x ligands
prior["lr_network"]                    # from, to, database, source
prior["weighted_networks"]["lr_sig"]   # from, to, weight (also "gr")
prior["manifest"]
```

- Three files per species: `ligand_target_matrix_nsga2r_final[_mouse].rds`,
  `lr_network_{human,mouse}_21122021.rds`, `weighted_networks_nsga2r_final[_mouse].rds`.
  The MD5 constants are copied from the record's `MD5SUMS`; any mismatch rejects the conversion, and no cache is written.
- Cache directory: an explicit `cache_dir`, otherwise `$SCTIDY_NICHENET_DIR`, otherwise `~/.cache/sctidy/nichenet`.
  It writes `nichenet_v2_<species>.h5` and `nichenet_v2_<species>.json` (DOI, source file names and MD5,
  SHA-256 after conversion, conversion time, scTidy version, shape of each table, citation). Downloads are staged in a temporary directory inside the cache
  and deleted after conversion; files in `source_dir` are not modified. An existing conversion is reused by default; only `overwrite=True` rebuilds it.
- `load_nichenet_prior` checks SHA-256. If the files are missing, it raises an error that explains how to run `download_nichenet_prior`;
  it never downloads implicitly. The human prior is about 340 MB and the mouse prior about 260 MB (HDF5, gzip). One conversion takes about 30-40 s,
  with peak memory of about 1.6 GB.
- Species accepts only `human`/`mouse` (normalized through `sctidy.core._species`); `run_nichenet` also checks
  the species in the prior manifest.

## Analysis

```python
from sctidy.communication import nichenet as nn

result = nn.run_nichenet(
    adata, source="X", groupby="celltype", receiver="Tcell",
    condition_column="condition", condition_oi="stim", condition_reference="ctrl",
    sender="all", species="human",            # prior=None -> load_nichenet_prior(species, cache_dir)
)
result["ligand_activities"]                   # test_ligand, auroc, aupr, aupr_corrected, pearson, rank
result["ligand_target_matrix"]                # ligands x targets, prepared for plotting
nn.plot_nichenet_ligand_target_heatmap(result)

# sctidy_object facade (same keyword arguments, returns the same dict)
sct.run_nichenet(source="X", groupby="celltype", receiver="Tcell", condition_column="condition",
                condition_oi="stim", condition_reference="ctrl")
```

`source` must be registered in `adata.uns['sctidy']['sources'][source]['kind']` as
`log1p_normalized` (the same as the Seurat `data` layer: natural-log log1p normalized expression). An unregistered source or any other scale raises an error directly;
it is not guessed. Only single-cell objects are accepted. The input object is not modified, and no files are saved.

| Function | nichenetr counterpart | Defaults |
| --- | --- | --- |
| `run_nichenet` | `nichenet_seuratobj_aggregate` | `sender='all'`, `expression_pct=0.10`, `log2_fc_cutoff=0.25`, `regulation='DE'`, `filter_top_ligands=True`, `top_n_ligands=30`, `top_n_targets=200`, `cutoff_visualization=0.33` |
| `predict_ligand_activities` | `predict_ligand_activities` (single ligand) | — |
| `get_weighted_ligand_target_links` | same name | `n=250` |
| `prepare_ligand_target_visualization` | same name | `cutoff=0.25` |
| `get_weighted_ligand_receptor_links` | same name | — |
| `get_expressed_genes` | same name (Seurat v3+ branch) | `pct=0.10` |
| `process_table_to_ic` | same name | `table_type='expression'` |
| `generate_info_tables` | same name | `scenario='case_control'` |
| `generate_prioritization_tables` | same name | all weights are 1 (with `one_condition` the two condition-specificity weights are 0) |
| `plot_nichenet_ligand_target_heatmap` | `make_heatmap_ggplot` (plotnine) | `color='purple'`, `legend_title='Regulatory potential'` |

`run_nichenet` steps: expressed genes (detection fraction within the cell type ≥ `expression_pct`) → condition DE in receiver cells
(port of Seurat `FindMarkers` wilcox, `min.pct=expression_pct`, `logfc.threshold=0.1`,
Bonferroni) → gene set with `adjusted_p_value <= 0.05` and |avg_log2_fc| ≥ `log2_fc_cutoff` → expressed ligands that have expressed receptors →
ligand activity (AUROC/AUPR/corrected AUPR/Pearson; ROCR curves and caTools trapezoidal integration), sorted by `aupr_corrected`,
with ties at `top_n` kept → ligand-target and ligand-receptor matrices (ordered by `ward.D2` hierarchical clustering; R `cor` reproduced bit for bit)
→ sender-cell ligand log2FC. Returns one dict: `ligand_activities`, `top_ligands`, `top_targets`,
`top_receptors`, `ligand_target_matrix`, `ligand_target_df`, `ligand_activity_matrix`,
`ligand_receptor_matrix`, `ligand_receptor_df`, `ligand_lfc_matrix`, `sender_de`,
`receiver_de`, `geneset_oi`, `background_expressed_genes`, `expressed_ligands`,
`expressed_receptors`, `potential_ligands`, `parameters`, `provenance`.

## Differences from nichenetr

1. Output labels do not go through R `make.names` (nichenetr's aggregated matrices turn `HLA-A` into `HLA.A`); the original gene names are kept.
2. `regulation='down'` takes `avg_log2_fc <= -log2_fc_cutoff`. Upstream nichenetr 2.2.1.1 (`application_prediction.R`) writes
   `avg_log2FC <= log2_fc_cutoff`, that is `<= +log2_fc_cutoff`, which also includes unchanged genes. scTidy intentionally does not reproduce this; only this option differs from upstream.
   `regulation='DE'` and `'up'` match upstream.
3. A ligand-target matrix that contains non-finite values raises an error (in R, `sd()` becomes NaN and then fails at the `if`).
4. The features of `generate_info_tables` are the de-duplicated ligands followed by the receptors. Genes in `lr_network_filtered` that are not in the data
   raise an error directly (R `FindAllMarkers`/`AverageExpression` fail in the same way); they are not dropped silently.
5. `run_nichenet` does not create combined plots, dotplots, LFC plots or AUPR histograms; only a separate ligand-target heatmap function is provided.
   plotnine has no top x axis, so the x axis is at the bottom (the ggplot2 version has it at the top).
6. The Seurat `FindMarkers` port uses the presto normal approximation (as Seurat does when presto is installed; the reference R environment
   R 4.6.2 / Seurat 6.0.1 has presto 1.1.0 installed, so the oracle goes through `presto::wilcoxauc`, verified with `trace()` on
   2026-11-30). R without presto uses `wilcox.test`, which is an exact test when each group has < 50 cells and there are no ties, so the p values
   would differ. The oracle data therefore has ≥ 60 cells per group and contains zeros; in that case both use the same continuity-corrected normal approximation.
7. Also returns `ligand_lfc_matrix`, `sender_de`, `receiver_de`, `ligand_activity_matrix`,
   `expressed_*`, `potential_ligands`, `parameters` and `provenance`, for traceability.
8. The prior is loaded from the HDF5 conversion cache, and the species is checked (in nichenetr the user calls `readRDS`).
9. The expression input must be an explicitly registered log1p source.
10. Sender-cell DE uses the Seurat `FindMarkers` default `min.pct=0.01`: nichenetr passes `expression_pct`
    through `...` to `get_lfc_celltype` and then to `FindMarkers`, where the parameter name does not match and it is ignored; the port behaves the same way.

## Validation

- Default test `tests/communication/test_sc_nichenet.py`: synthetic prior and expression (`tests/fixtures/nichenet/`,
  generated by `make_fixture.py`/`make_fixture.R`, no Zenodo data); frozen nichenetr outputs
  (generated by `generate_inputs.py` + `exporter.R` in `benchmarks/nichenet_frozen/` under R 4.6.2 /
  Seurat 6.0.1 / presto 1.1.0; versions are in `versions.json`);
  error paths, non-mutation, the facade, and mocked downloads (`nichenet_prior._download` is replaced; the tests never access the network).
- `tests/communication/test_sc_nichenet_r_oracle.py` (`SCTIDY_RUN_R_ORACLES=1`): all tables from nichenetr 2.2.1.1 +
  Seurat 6.0.1 (R 4.6.2) on the same synthetic input, tolerance 1e-10. Largest observed absolute differences: ligand activity
  ≤ 1.7e-16, ligand-target/ligand-receptor matrices and long tables 0, ligand LFC 8.9e-16, info tables ≤ 4.5e-13
  (mean expression is around 380), three prioritization settings ≤ 4.5e-13.
- `tests/io/test_nichenet_prior_rds_oracle.py` (opt-in; needs `SCTIDY_NICHENET_SOURCE_DIR` or
  `nichenet_source_dir` in `tests/local_paths.toml`): for 6 real `.rds` files, R `readRDS`
  exports the types, class, dimnames, strings (including NA positions) and the raw bits of doubles, and `read_rds` must be identical.
  The conversion and loading results for both species must be bit-identical to the rds contents.

## Citation and license

- Browaeys R, Saelens W, Saeys Y. NicheNet: modeling intercellular communication by linking
  ligands to target genes. *Nat Methods* 17, 159–162 (2020). doi:10.1038/s41592-019-0667-5
- NicheNet v2 prior: Zenodo, doi:10.5281/zenodo.7074291, CC-BY 4.0 (attribution required when used; scTidy no longer redistributes it).
- nichenetr 2.2.1.1, commit `66f90d5`, GPL-3. The port scope, source file hashes and modifications are in
  `licenses/nichenetr/NOTICE.md`. The curve/integration behaviour of ROCR (GPL ≥ 2) and caTools (GPL-3) is ported as well.

Citation (2026-11-30): scTidy Methods text cites (verified via Crossref 2026-11-30):
Browaeys R, Saelens W, Saeys Y. NicheNet: modeling intercellular communication by
linking ligands to target genes. Nat Methods 17:159-162 (2020).
doi:10.1038/s41592-019-0667-5.
