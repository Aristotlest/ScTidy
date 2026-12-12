# ORA synthetic R oracle

Synthetic marker tables of real gene symbols (two clusters, human and mouse); no real
research samples.

## Current oracle (clusterProfiler 4.22)

Reference: R 4.6.2, clusterProfiler 4.22.0, enrichit 0.2.7, GOSemSim 2.40.0, qvalue 2.46.0,
OrgDb 3.24.6, GO.db 3.24.0. `run_oracle.R` has two modes:

- `go`: the five GO cases, Wang matrix, warnings and versions, offline; output is the
  committed `tests/fixtures/ora/fixture`, checked by `tests/stats/test_overrepresentation_oracle.py`.
- `kegg`: the five KEGG cases (human/mouse all and significant, human explicit universe)
  against live downloads; clusterProfiler fetches KEGG from rest.kegg.jp and its category
  table from the YuLab server. Run by the opt-in online test
  `tests/stats/test_kegg_online_oracle.py` (`SCTIDY_RUN_NETWORK_TESTS=1`) into a temporary
  directory. No KEGG data are committed.

```bash
# from the repository root
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  "$SCTIDY_RSCRIPT" --vanilla benchmarks/ora/run_oracle.R \
  <out dir> "$SCTIDY_R_SCRIPTS_DIR"/run_overrepresentation_analysis.R go
```

`export_reference_data.R` (same R library) exports the GOSemSim 2.40 graph, GO.db
ancestors and versions used by `scripts/build_go_annotation_db.py` to build
`annotations/go_3.24.sqlite`.

## Historical live comparison (clusterProfiler 4.14.6, 2026-11-19)

The rest of this file and `fixture/` (this directory) record the earlier live-KEGG
comparison against clusterProfiler 4.14.6, DOSE 4.0.1, GOSemSim 2.32.0, qvalue 2.38.0 and
OrgDb/GO.db 3.20.0. R and Python fetched live KEGG in the same window (R 11:19:35–11:21:41
UTC; Python 11:20:16–11:20:46 UTC); downloaded memberships were identical. `run_python.py`
and `compare.py` belong to that run; the current `run_oracle.R` no longer has its live
interface, and the 3.20 snapshot it used was retired.

Start the independent R and Python commands close together. All output writes
here are explicit developer oracle operations; the production API does not save.
`comparison.json` records every tested maximum relative and absolute error,
NA mismatch, term intersection/differences and exact ratio/count checks.

| Case | R / Python rows | Intersection | Only R / only Python | max rel p | max rel BH | max rel q |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| hsa KEGG all | 108 / 108 | 108 | 0 / 0 | 1.04e-14 | 8.88e-15 | 6.36e-14 |
| hsa KEGG significant | 44 / 44 | 44 | 0 / 0 | 1.04e-14 | 7.52e-15 | 6.36e-14 |
| mmu KEGG all | 108 / 108 | 108 | 0 / 0 | 9.38e-15 | 9.71e-15 | 8.28e-15 |
| mmu KEGG significant | 49 / 49 | 49 | 0 / 0 | 9.38e-15 | 9.71e-15 | 8.28e-15 |
| hsa GO BP all | 1340 / 1340 | 1340 | 0 / 0 | 8.46e-13 | 6.98e-14 | 7.11e-13 |
| hsa GO BP significant | 664 / 664 | 664 | 0 / 0 | 8.46e-13 | 6.98e-14 | 7.11e-13 |
| hsa GO BP simplified | 204 / 204 | 204 | 0 / 0 | 7.63e-14 | 6.98e-14 | 7.53e-14 |

Count, GeneRatio, BgRatio, Description and geneID memberships match in every
case; no qvalue NA mismatch. Simplified term sets match exactly. R reported two
5% unmapped-symbol warnings for the synthetic mouse markers; these rows are
correctly dropped. The Wang matrix and qvalue success/failure fixtures are
separate direct R numerical checks.

## GO snapshot option (a)

Option (a) was selected because local 3.20 source SQLite files provide the same
GOALL propagation and evidence-code coverage as this R installation, with a
reproducible version and no R runtime dependency. Store unique term/gene pairs
across **all** evidence codes, intersect term IDs with GO.db GOTERM, and compress
memberships per term. The independent snapshot contains human/mouse BP/CC/MF,
GO descriptions, GOSemSim reference graph order and GO.db ancestor counts.
SHA256 source hashes and source metadata are in its `metadata` table.

Build inputs are explicit and immutable; run only when deliberately rebuilding:

```bash
# GO_R_LIBS / GO_RSCRIPT: the R 4.4.3 / Bioconductor 3.20 installation holding the 3.20 source SQLite files
R_LIBS_USER="$GO_R_LIBS" \
  "$GO_RSCRIPT" --vanilla \
  benchmarks/ora/export_reference_data.R /tmp/ora-reference
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CONDA_NO_PLUGINS=true \
  PYTHONPATH=. python -B \
  benchmarks/ora/build_go_snapshot.py /tmp/ora-reference --r-library "$GO_R_LIBS"
```

The build fails rather than replacing an existing output, and aborts above
80,000,000 bytes before publishing the snapshot. The shipped file is 25,370,624
bytes, so even the uncompressed addition is below the 80 MB limit.
The same file as a ZIP_DEFLATED wheel data member occupies 13,491,811 bytes
(measured separately; no complete wheel was built). No existing SYMBOL conversion
semantics were changed. KEGG descriptive category labels are
from clusterProfiler 4.14.6's category data, exported by the same reference script;
only those labels are static. Runtime pathway members/names are always online.

## Targeted verification

To respect the final constraint limiting pyproject changes to module/data entries,
the network marker is registered in the pytest invocation's existing config override:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CONDA_NO_PLUGINS=true \
  python -B -m pytest \
  tests/test_overrepresentation*.py tests/stats/test_enrichment_gene_symbols.py \
  tests/test_wheel_packaging.py -q -o 'markers=network: live KEGG REST integration'
```

The suite covers mocked REST, mapping/filter/top-n boundaries, hypergeometric/BH,
qvalue NA/filters, explicit universes, Wang tie resolution, frozen R comparisons,
GO ALL families, actual human/mouse KEGG networking and packaging drift. Packaging
checks are static module/data registration evidence; they do not claim an installed
wheel test. Known differences and stricter input validation are documented in
[OVERREPRESENTATION.md](../../docs/OVERREPRESENTATION.md). This synthetic comparison
does not establish biological validity or universal parity with arbitrary R sessions.

Final run: exit 0, **73 passed, 0 failed, 11 subtests passed**, in 47.20 seconds,
including both live network tests. All 14 warnings are upstream Matplotlib /
Pyparsing deprecations. Baseline before changes: 7 passed, 11 subtests passed,
14 warnings. No whole-repository test run or dependency installation was performed.
