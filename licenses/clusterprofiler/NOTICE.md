# clusterProfiler / enrichit / GOSemSim / qvalue / enrichplot ports

scTidy's over-representation, GO-simplify, GSEA and GSEA-plot routes reproduce the
arithmetic of the clusterProfiler 4.22 family without an R runtime:

| scTidy module | Upstream behaviour reproduced |
| --- | --- |
| `stats/_ora_stats.py` | enrichit 0.2.7 `ora_gson` + `get_enriched` (engine of `enrichGO`/`enrichKEGG`) |
| `_r/qvalue.py` | qvalue 2.46 `pi0est`/`qvalue`; enrichit 0.2.7 `calculate_qvalue` cascade |
| `stats/_ora_go.py` | GOSemSim 2.40 Wang semantic values (`getSV`); clusterProfiler `simplify` selection |
| `stats/_ora_data.py` | clusterProfiler `download_KEGG` membership/name semantics (data downloaded live from KEGG; nothing redistributed) |
| `stats/overrepresentation.py`, `regulon/annotation.py` | clusterProfiler 4.22 `enrichGO`/`enrichKEGG`/`bitr`, enrichit `EXTID2NAME` |
| `stats/fgsea_gsea.py::run_fgsea_gsea`, `stats/_fgsea_core.py` (`enrichit_gsea_multilevel_cpp`) | clusterProfiler 4.22 `GSEA` via enrichit 0.2.7 `gsea_gson` (multilevel kernel) |
| `stats/gsea_plotting.py` | enrichplot 2.0.0 `gseaplot2` panels and rank band |

Upstream packages (installed DESCRIPTION files from the R 4.6.2 / Bioconductor 3.24
reference environment are reproduced here):

| Package (version) | Author / maintainer | Licence | File |
| --- | --- | --- | --- |
| clusterProfiler 4.22.0 (git `dafc696`) | Guangchuang Yu | Artistic-2.0 | `clusterProfiler-DESCRIPTION` |
| enrichit 0.2.7 (CRAN) | Guangchuang Yu | Artistic-2.0 | `enrichit-DESCRIPTION` |
| GOSemSim 2.40.0 (git `ebe609f`) | Guangchuang Yu | Artistic-2.0 | `GOSemSim-DESCRIPTION` |
| enrichplot 2.0.0 (git `4856e2d`) | Guangchuang Yu | Artistic-2.0 | `enrichplot-DESCRIPTION` |
| qvalue 2.46.0 (git `49e1763`) | John D. Storey, Andrew J. Bass, Alan Dabney, David Robinson | LGPL (unversioned) | `qvalue-DESCRIPTION` |

`Artistic-2.0.txt` and `LGPL-3.txt` are R's copies of these licences. The Free
Software Foundation lists the Artistic License 2.0 as compatible with the GPL; qvalue's
unversioned LGPL permits use under LGPL-3, which is compatible with GPL-3. The
modules are conveyed as part of scTidy under the terms in the top-level NOTICE.md.

Validation: `tests/stats/test_overrepresentation_oracle.py`,
`tests/regulon/test_regulon_clusterprofiler_oracle.py`, `tests/stats/test_cp_gsea_r_oracle.py`,
`tests/stats/test_gsea_plotting.py`, and the opt-in live KEGG oracle
`tests/stats/test_kegg_online_oracle.py`. This notice is not a legal opinion.
