# scran scoreMarkers R oracle

Reference for `sc_markers.score_markers`: scran 1.42.0 / scuttle 1.24.0 (R 4.6.2; regenerated 2026-11-30, values identical to the earlier R 4.4.3 / scran 1.34.0 export)
`scoreMarkers(x, groups)` with defaults, on synthetic log-normalized matrices
(dgCMatrix; the exporter asserts the dense result is `all.equal`). Cases: `main`
(4 groups of 30/25/12/6 cells, factor levels not sorted, all-zero, constant,
zero-within-group-variance and heavily tied genes) and `tiny` (3 groups of 8/5/2).

```bash
cd benchmarks/score_markers
"$SCTIDY_RSCRIPT" --vanilla exporter.R fixture   # reference R 4.6.2
```
