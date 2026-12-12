# Seurat SNN + ModularityOptimizer oracle

`exporter.R` builds two synthetic embeddings with the R RNG. It then exports:
- the exact neighbours from Seurat 6.0.1 `FindNeighbors(nn.method = "rann", k.param = 20)` and the resulting SNN graph
- the SNN graph from the default `nn.method = "annoy"` search, which `build_neighbors(route='seurat')` (default `nn_method='annoy'`) reproduces bitwise
- raw `RunModularityClusteringCpp` labels and `FindClusters` labels for algorithms 1–3, resolutions 0.3/0.8/1.5 and seeds 0/7, plus one alternative-modularity case
- a crafted `GroupSingletons` tie case

Regenerate:

```bash
cd benchmarks/seurat_snn_louvain   # from the repository root
"$SCTIDY_RSCRIPT" --vanilla exporter.R fixture   # reference R 4.6.2
```

`leiden_exporter.R` adds `FindClusters(algorithm = 4)` labels on the same SNN graphs (resolutions 0.3/0.8/1.5, seeds 0/7): `<ds>_leiden_clusters.tsv` with the default `leiden_method = "leidenbase"` (what `find_clusters(method='seurat', cluster_method='leiden', leiden_method='leidenbase')` reproduces) and `<ds>_leiden_igraph_clusters.tsv` with `leiden_method = "igraph"` (what `find_clusters(method='seurat', cluster_method='leiden')` reproduces with its default `leiden_method='igraph'`). Versions are in `fixture/leiden_versions.json` (R 4.6.2, Seurat 6.0.1, leidenbase 0.1.37, igraph 2.3.4).

```bash
"$SCTIDY_RSCRIPT" --vanilla leiden_exporter.R fixture
```

Checked by `tests/clustering/test_sc_snn_clustering_oracle.py`, which skips when the fixture is absent. Versions are recorded in `fixture/versions.json`. The ModularityOptimizer port was transcribed from the Seurat 5.3.0 C++ source. Its identity with the installed Seurat 6.0.1 binary rests on this fixture (regenerated 2026-11-30 under R 4.6.2; every data file is identical to the earlier Seurat 5.4.0 export).
