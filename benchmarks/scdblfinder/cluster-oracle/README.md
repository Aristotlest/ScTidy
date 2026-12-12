# scDblFinder 1.28.0 cluster sampling and createDoublets oracles

Synthetic data: 40 genes × 120 cells, 40 cells each in A/B/C; matrix seed=1, native scDblFinder seed=42, returnType="counts", no scoring. The default request is 1500 artificials (1350 ordinary requested, 150 metacell requested). This applies only to the verified 1.28.0 function-body positions (the at= line numbers of trace depend on the function body; getCellPairs/getArtificialDoublets/.getMetaCells did not change between 1.20.2 and 1.28.0, and the fixture has been re-run with 1.28.0).

Run (from the repository root):

```bash
R="$SCTIDY_RSCRIPT"
F=benchmarks/scdblfinder/cluster-oracle/fixture
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
$R --vanilla benchmarks/scdblfinder/cluster-oracle/exporter.R $F
$R --vanilla benchmarks/scdblfinder/cluster-oracle/exporter_create.R $F
cp -a $F/. tests/fixtures/scdblfinder/cluster-oracle/fixture/
python -B -m pytest tests/qc/test_scdblfinder_cluster_oracle.py -q
```

Provenance: reuses the verified exporter and verify_native_capture method from `/tmp/scdbl-cluster-oracle-67721/`. `.getMetaCells` captures the real local members at at=5 in the same trace, recomputes mu on exit and enforces max_abs_diff==0. getCellPairs/getArtificialDoublets use exit capture; on.exit untraces all three functions, including on error paths. Members were not re-sampled and the installed package was not modified. The JSON stores the native mu, local cell ID/cluster, 1-based member/pair indices and deterministic triplet i<j<k ancestors; the CSV stores the full synthetic input and the member table.

Python fixed_members uses 0-based row indices of the corresponding input matrix, given in pools order and, within each cluster, in metacell order; simulate accepts the metacell and triplet groups separately (both mapped to the trimmed tx). The replay matches member by member and ancestor by ancestor; mu float tolerance 1e-14. In the current fixture, trimming matches cell by cell. The number of metacells per cluster, the member-count formula, sampling without replacement, and the per-kind counts of the R pair replay are asserted strictly (ordinary=1152, metacell=12, triplet=1).

Deduplication after pair sampling with an independent RNG affects the ordinary count; Python free sampling only checks the per-origin distribution (5% or 3-pair tolerance) and the ordinary total (5%), and does not claim pair-by-pair identity. The metacell/triplet totals are strictly equal. Trimming, quotas and the default random path were not changed; cross-language score/call parity is not guaranteed. Native R gives one low read counts warning (synthetic fixture); this is not a research-data acceptance check.

## createDoublets replay (`exporter_create.R`)

30 genes × 24 cells, 3 clusters, 40 cross-cluster pairs. After `set.seed(7)`, the installed `createDoublets(adjustSize=halfSize=resamp=0.25)` is called; its `sample.int` sequence is replayed to get the adjusted/halved subsets, and a copy of the function in which `rpois`/`as.integer` are mapped to identity is used to get the pre-Poisson means → `create_doublets.json` (currently 4 pairs are both adjusted and halved). `test_create_pairs_replays_r_create_doublets` injects the R subsets and Poisson draws, and asserts that the pre-Poisson means and final counts of Python `create_pairs` match R (1e-12), and that the adjusted means differ from a simple sum. R's size adjustment recycles the factor vector in column-major order (for gene g and adjusted pair j it uses `factor[(j*G+g) mod m]`); Python reproduces R's actual computation.
