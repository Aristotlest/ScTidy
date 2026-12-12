# Regulon ORA R oracle

Reference for `sc_regulon_annotation.annotate_pyscenic_regulons_go_kegg`:
`annotate_pyscenic_regulons.R` from `$SCTIDY_R_SCRIPTS_DIR` (R 4.6.2, clusterProfiler 4.22.0,
enrichit 0.2.7, org.Mm.eg.db/org.Hs.eg.db 3.24.6, GO.db 3.24.0). Synthetic regulons of real
gene names; no research data. Mode `go` keeps the GO enrichment types of every case and
runs offline; its output is the committed fixture directory. Mode `kegg` keeps only KEGG
and lets clusterProfiler download live KEGG data and its YuLab category table; it is run
by the opt-in online test `tests/stats/test_kegg_online_oracle.py` (`SCTIDY_RUN_NETWORK_TESTS=1`)
into a temporary directory. No KEGG data are committed.

```bash
# from the repository root
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  "$SCTIDY_RSCRIPT" --vanilla benchmarks/regulon_ora/exporter.R \
  tests/fixtures/regulon_ora/fixture "$SCTIDY_R_SCRIPTS_DIR"/annotate_pyscenic_regulons.R go   # ~2 min
SCTIDY_R_LIBS=<R reference library> python -B benchmarks/regulon_ora/build_go_keys.py
```

Cases (each mode keeps its own enrichment types): `mouse` (GO BP/MF/CC + KEGG), `mouse_loose`
(`regulon_names`, cutoffs 1, top 5, `min_target_genes=10`; GO BP + KEGG), `human` (GO BP/CC +
KEGG), `entrezid` and `ensembl` (mouse, GO BP/MF + KEGG), `ensembl_hybrid` (one unmapped
Ensembl ID, enrichGO's hybrid key space). Per case: `*_annotation.tsv`, `*_summary.tsv`, `*_warnings.txt` (R warnings in
order) and `*_full.tsv` (every `enrichResult@result` row of `full_results`).

`build_go_keys.py` writes `annotations/go_3.24_keys.sqlite` (OrgDb 3.24.6 ENTREZID–SYMBOL/
ENSEMBL pairs in OrgDb row order) from the same OrgDb sqlite files as `go_3.24.sqlite`.
