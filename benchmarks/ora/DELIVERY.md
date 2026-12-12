# ORA delivery record for this batch

> Historical record (2026-11-19, clusterProfiler 4.14.6 / OrgDb·GO.db 3.20). Since 2026-11-27, ORA reproduces clusterProfiler 4.22 / enrichit 0.2.7, and the GO snapshot is `annotations/go_3.24.sqlite`; see README.md and docs/OVERREPRESENTATION.md.

Done: marker-table entry point, live KEGG, offline GOALL 3.20, Wang simplify, and a bounded R comparison.
This record describes only the current batch; no full-repository tests, dependency installs, commits or pushes were done.
The 7 specified historical validation snapshots were withdrawn as authorized; they are not part of the change list.
The `add_enrichment_gene_symbols` implementation was not changed; the original local gene-set kernel only had its public name changed to `enrich_gene_sets`.

## GO source and package size

Option (a) was chosen: org.Hs.eg.db / org.Mm.eg.db / GO.db are all 3.20.0, including GOALL ancestor propagation;
duplicates across evidence codes are removed, but evidence codes are not filtered. Wang uses the raw ordered relation graph exported by GOSemSim 2.32.0, and ancestor counts come from GO.db.
At runtime it only reads SQLite from Python, does not depend on R, and does not fetch GO from the network. Source versions and SHA256 are in the SQLite metadata table.
The reason for this choice is semantic alignment with the local R reference databases, with a manageable compressed size.
The GO SQLite is **25,370,624 bytes**; as a single standard ZIP_DEFLATED wheel data member it is **13,491,811 bytes**.
The latter is a measured single-file compression; no full wheel was built, so no full-wheel size difference is claimed.
The added source size is below the 80 MB limit even uncompressed; the actual fixture files total **410,646 bytes**.

## Same-time R comparison

R: 2026-11-19 11:19:35–11:21:41 UTC; Python: 11:20:16–11:20:46 UTC.
For the independently downloaded hsa/mmu KEGG term–ENTREZID pair sets, the symmetric difference is 0 in both cases.
The term sets below are keyed by (cluster, ID); before and after simplification are compared separately.

| Item | Intersection | R only | Python only | Max relative diff, p | Max relative diff, p.adjust | Max relative diff, qvalue |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| hsa_go_all | 1340 | 0 | 0 | 8.457e-13 | 6.981e-14 | 7.11e-13 |
| hsa_go_significant | 664 | 0 | 0 | 8.457e-13 | 6.981e-14 | 7.11e-13 |
| hsa_go_simplified | 204 | 0 | 0 | 7.626e-14 | 6.981e-14 | 7.531e-14 |
| hsa_kegg_all | 108 | 0 | 0 | 1.043e-14 | 8.877e-15 | 6.357e-14 |
| hsa_kegg_significant | 44 | 0 | 0 | 1.043e-14 | 7.52e-15 | 6.357e-14 |
| mmu_kegg_all | 108 | 0 | 0 | 9.378e-15 | 9.714e-15 | 8.283e-15 |
| mmu_kegg_significant | 49 | 0 | 0 | 9.378e-15 | 9.714e-15 | 8.283e-15 |

For all compared items, Count, GeneRatio, BgRatio, Description and the geneID member sets agree, and the qvalue NA positions do not differ.
Significant: hsa KEGG 44, mmu KEGG 49, hsa GO BP 664; after GO simplify, 204 in each case.
The full per-item absolute/relative errors are recorded in the local `comparison.json` (contains KEGG-derived data, not shipped with the repository).

## Verification commands and actual results

Command before the change (same thread environment, the specified sctidy Python with -B):
`-m pytest tests/stats/test_overrepresentation.py -q`: exit code 0, 7 passed, 11 subtests passed, 14 warnings.
Final bounded command:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CONDA_NO_PLUGINS=true \
python -B -m pytest \
  tests/test_overrepresentation*.py tests/stats/test_enrichment_gene_symbols.py \
  tests/test_wheel_packaging.py -q \
  -o 'markers=network: live KEGG REST integration'
```

Final exit code **0**: **73 passed, 0 failed, 11 subtests passed, 14 warnings, 47.20 seconds**.
The two hsa/mmu KEGG network tests actually ran. All warnings are upstream Matplotlib/Pyparsing deprecation notices.
The network marker is registered by override in this command's configuration, following the last request; pyproject only gains module/data entries.
The packaging test is a static module-registration check; the GO data registration was also checked, and pyproject has no other semantic changes.
The R oracle, the Python live run and the snapshot build were all actually completed; these finished long jobs were not re-run.

## Points that still differ from R

- SYMBOL mapping reuses the original human 3.23.1 / mouse 3.23.0 snapshots, while the R oracle uses 3.20.0; uncovered genes may differ.
- KEGG is updated over time; it is cached in-process rather than refreshed continuously; the static category/subcategory are display labels from 4.14.6 only.
- SciPy and R floating-point algorithms, pandas row indexes, and some input checks/warnings differ; no bitwise parity is claimed.
- The qvalue pi0/q algorithm matches R, including its behaviour in common failure cases; the unused lfdr density/spline is not computed, and matching R in additional ill-conditioned smoothing failures is not guaranteed.
- An explicit universe keeps R's annotated-query denominator behavior; when n>N, Python raises a clear error instead of propagating R's undefined probability.
- The non-default R global option enrichment_force_universe=TRUE is not reproduced; synthetic validation only, no real research data were used.

## File list and diff

The table below is based on a file-by-file text comparison against the isolated backup taken at the start, not on git queries; binary files are listed by actual byte size.
This report itself is also a new file; the complete final count is recorded in the delivery message.

| Path | Text + / − or binary size |
| --- | ---: |
| `_ora_data.py` | +96 / −0 |
| `_ora_go.py` | +63 / −0 |
| `_ora_kegg_categories.py` | +580 / −0 |
| `_ora_stats.py` | +69 / −0 |
| `annotations/go_3.20.sqlite` | 25,370,624 bytes |
| `benchmarks/ora/README.md` | +106 / −0 |
| `benchmarks/ora/build_go_snapshot.py` | +16 / −0 |
| `benchmarks/ora/compare.py` | +50 / −0 |
| `benchmarks/ora/comparison.json` | +238 / −0 |
| `benchmarks/ora/export_reference_data.R` | +17 / −0 |
| `benchmarks/ora/fixture/hsa_go_all.tsv.gz` | 69,168 bytes |
| `benchmarks/ora/fixture/hsa_go_significant.tsv.gz` | 37,162 bytes |
| `benchmarks/ora/fixture/hsa_go_simplified.tsv.gz` | 13,781 bytes |
| `benchmarks/ora/fixture/hsa_kegg_all.tsv.gz` | 8,423 bytes |
| `benchmarks/ora/fixture/hsa_kegg_membership.tsv.gz` | 121,140 bytes |
| `benchmarks/ora/fixture/hsa_kegg_names.tsv.gz` | 4,625 bytes |
| `benchmarks/ora/fixture/hsa_kegg_significant.tsv.gz` | 4,050 bytes |
| `benchmarks/ora/fixture/mmu_kegg_all.tsv.gz` | 8,836 bytes |
| `benchmarks/ora/fixture/mmu_kegg_membership.tsv.gz` | 130,689 bytes |
| `benchmarks/ora/fixture/mmu_kegg_names.tsv.gz` | 4,563 bytes |
| `benchmarks/ora/fixture/mmu_kegg_significant.tsv.gz` | 4,700 bytes |
| `benchmarks/ora/fixture/qvalues.tsv.gz` | 123 bytes |
| `benchmarks/ora/fixture/versions.txt` | +9 / −0 |
| `benchmarks/ora/fixture/wang.tsv.gz` | 3,196 bytes |
| `benchmarks/ora/markers.tsv` | +81 / −0 |
| `benchmarks/ora/run_oracle.R` | +47 / −0 |
| `benchmarks/ora/run_python.py` | +34 / −0 |
| `docs/API_PARAMETER_DECISIONS.md` | +1 / −1 |
| `docs/API_REFERENCE.md` | +1 / −1 |
| `docs/DEVELOPMENT_GUIDE.md` | +2 / −2 |
| `docs/OVERREPRESENTATION.md` | +102 / −5 |
| `docs/PYTHON_R_API_INVENTORY.md` | +3 / −2 |
| `docs/REGULON_ANNOTATION.md` | +1 / −1 |
| `docs/api_manifest.json` | +66 / −4 |
| `gene_annotation_db.py` | +88 / −0 |
| `overrepresentation.py` | +106 / −2 |
| `pyproject.toml` | +3 / −2 |
| `requirements/ora.txt` | +3 / −1 |
| `sc_regulon_annotation.py` | +2 / −2 |
| `tests/stats/test_enrichment_gene_symbols.py` | +1 / −1 |
| `tests/stats/test_overrepresentation.py` | +18 / −18 |
| `tests/stats/test_overrepresentation_clusterprofiler.py` | +136 / −0 |
| `tests/stats/test_overrepresentation_oracle.py` | +66 / −0 |

| `benchmarks/ora/DELIVERY.md` | new, this report |

## Execution identity and evidence limits

The actual executor was Codex, single writer, no subtasks dispatched; it stopped writing at delivery.
The requested model in session audit 01a1f37c-b568-7853-a4fc-995033971776 is `gpt-6.1-sol`,
and the model_provider identifier in the session metadata is `qiuqiu`. This is evidence of the request/routing identifier; it cannot be used to claim the underlying service provider.
The readable audit for this run does not give the actual request host, underlying provider, upstream returned model or fallback chain, so these identity items cannot be verified;
system role statements, configuration defaults and model self-reports are not treated as evidence of what was actually returned.
This was an implementer self-check and numerical oracle comparison; it does not claim to be another coordinator's independent acceptance.
