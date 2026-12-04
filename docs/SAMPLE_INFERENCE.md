# From annotation to sample-level inference

After QC, doublet handling and cell annotation, keep the non-negative integer counts for all genes (not normalized, log, scaled or integrated expression, and not HVG only). Samples/independent subjects are the unit of inference; cells are not biological replicates.

1. Call `summarize_composition` with the existing cell object, the annotations and a sample table that covers all cells. First look at the celltype support, `n_cells`, denominator and proportion of each sample. The composition summary is a descriptive result and gives no differential-abundance significance. Selecting some groups does not redefine the denominator: `all` includes unlabelled cells, and `labeled` includes only labelled cells; `missing='drop'` only excludes the category counts of NA labels. A measured sample in which a type is not seen gives zero, and an empty sample gives an NA proportion; do not confuse the two.
2. Call `aggregate_pseudobulk` on the same counts object with an explicit `source='layer:counts'` (or an X/raw confirmed to be counts), summing by sample×celltype. Check the real support and `included` in `pb.uns['sctidy']['pseudobulk']['support']`. Combinations that are unobserved or below `min_cells` do not produce fake zero pseudobulk rows. Insufficient real celltype support cannot be used to conclude that the cell type is biologically absent.
3. Extract the sample table from the target group that is actually included, and use `check_sample_design` to check replicate units, conditions, covariates and pairing. The full original sample table cannot replace the actual support of the target group. Full rank and the interface's hard minimum do not mean the design is scientifically valid.
4. Choose a DE backend that matches the study design, and give group, counts source, reference and contrast explicitly. `min_samples` is the number of samples needed by each gene's count filter; it is not the number of replicates per condition and does not guarantee scientific power.

## Two separate entry points

- [Independent-sample DE](../examples/pseudobulk_de_workflow.ipynb): 4 independent donors per condition, 8 in total, with balanced batch included explicitly; `run_pseudobulk_de` does not add donor as a fixed effect automatically.
- [Fully paired DE](../examples/paired_pseudobulk_de_workflow.ipynb): 6 patients, each with a control and a treated sample; `run_pseudobulk_de(..., design_mode='subject_fixed_effect')` uses subject fixed effects + condition, and does not automatically drop missing pairs, merge technical replicates or fill gaps.
- [Original sample-level example](../examples/sample_level_workflow.ipynb): keeps cases with NA labels, unobserved combinations, planned/empty samples and a real zero library. The descriptive support table does not mean all these inputs can go into DE; do not send this branch directly to DE.

Both DE examples reuse the original synthetic data, sample table and existing backends; T/B are demonstration groups, not a validation on real cell types. The order is counts → composition → pseudobulk → target-group design → independent or paired DE. Nothing is saved automatically, and there is no overall workflow wrapper. The original seed and artificial effects are not used to chase significance, and they do not guarantee every random behaviour of the backends.

## How to read the results

Results keep the full source feature axis in its original order. For `passed_filter=False`, the six statistic columns are real NaN. NA from Cook's/independent filtering or from tests that cannot be estimated is kept as is: it is not filled with zero, and rows are not dropped by significance. `log2_fold_change` is contrast/reference, that is treated/control in the examples; a positive value means higher in treated. The BH/FDR scope is only the set that the current group and contrast backend can test and that passes independent filtering; there is no unified correction across groups. `attrs` is convenience metadata, not a permanent audit; for real use, record the source, design and versions separately.

## Next steps (not implemented here)

The next direction for the identified gaps is ORA / preranked GSEA → signature scoring candidates. Trajectories, SCENIC and cell communication each need their own suitable backend, inputs and validation boundaries. This module does not specify or implement those algorithms and does not imply that a general interface exists.
