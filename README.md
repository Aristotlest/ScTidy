# ScTidy

ScTidy is a Python toolkit for single-cell and spatial transcriptomics.
It works directly on [AnnData](https://anndata.readthedocs.io) objects and
provides Python versions of widely used R methods (Seurat, SoupX, scDblFinder,
Monocle, CellChat, limma, ...), each tested against the original R output.
You do not need R to use it.

> Status: pre-release (0.1.1). Linux, Python 3.12.

![ScTidy architecture: inputs, the tidy core on AnnData/Scanpy, single-cell, spatial and downstream modules, and the recommended single-cell run](docs/images/architecture.png)

## Install

```bash
conda create -n sctidy python=3.12
conda activate sctidy
pip install "sctidy[scanpy,plotting] @ git+https://github.com/Aristotlest/ScTidy.git"
```

A C++ compiler is needed (it builds a small bundled extension).
Use `".[all]"` from a source checkout to install every optional feature.

## Quick start

ScTidy is built from **modules** (load → doublets → QC → normalise →
integrate → cluster → markers). Each module takes an AnnData and returns a new
one, so modules chain with the `>>>` pipe operator, and the same chain can be
applied to every sample in a folder. Every call is recorded, and ScTidy writes
the Methods paragraph for you.

### The 13 steps

Both quick starts below run the same modules in this order. Each step takes an
AnnData and returns a new one, so any step can be swapped or skipped:

1. **Load** — `find_10x_sample_paths` + `load_10x_samples`, or `read_sc_object` for h5ad/RDS
2. **Doublets** — `run_scdblfinder` + `remove_doublets`
3. **QC** — `run_qc_report` (per-sample MAD thresholds, before/after tables)
4. **Normalise** — `normalize_log1p`, or `run_sctransform`
5. **Variable genes** — `select_highly_variable`
6. **Scale** — `scale_data`
7. **PCA** — `run_pca`
8. **Integrate** — `run_harmony`, `run_seurat_integration` or `run_fastmnn`
9. **Graph** — `build_snn_graph`
10. **Cluster** — `find_snn_clusters`
11. **Embed** — `run_seurat_umap`
12. **Markers** — `find_all_markers`
13. **Provenance** — `methods_text` writes the Methods paragraph from the recorded calls

### Quick start 1 — one sample

Save this as `analysis.pyp` next to `data/donorA/outs/filtered_feature_bc_matrix/`
and run `python -m sctidy.pipeline analysis.pyp`:

```python
from sctidy.object_io import find_10x_sample_paths, load_10x_samples
from sctidy.sc_doublets import run_scdblfinder, remove_doublets
from sctidy.sc_qc_filter import run_qc_report
from sctidy.scanpy_workflow import normalize_log1p, select_highly_variable, scale_data
from sctidy.dimensionality import run_pca
from sctidy.sc_snn_clustering import build_snn_graph, find_snn_clusters, run_seurat_umap
from sctidy.sc_markers import find_all_markers
from sctidy.history import methods_text

samples = load_10x_samples(find_10x_sample_paths("data"), species="human")
adata = next(iter(samples.values()))

adata = (adata
         >>> run_scdblfinder(source="layer:counts", library_column="sample_id")
         >>> remove_doublets())
qc = run_qc_report(adata)
cells = qc["obj_filtered"]

result = (cells
    >>> normalize_log1p(source="layer:counts", layer="lognorm")
    >>> select_highly_variable(source="layer:lognorm", flavor="seurat", n_top_genes=2000)
    >>> scale_data(source="layer:lognorm", mask_var="highly_variable", allow_dense=True, max_value=10)
    >>> run_pca(source="layer:scaled", mask_var="highly_variable", n_comps=30)
    >>> build_snn_graph(reduction="pca", n_dims=30)
    >>> find_snn_clusters(resolutions=0.5)
    >>> run_seurat_umap(reduction="pca", dims=30))

markers = find_all_markers(result, source="layer:lognorm", groupby="seurat_louvain_res_0_5")
print(methods_text(result))
```

### Quick start 2 — several samples

Save this as `analysis.pyp` next to a `data/` folder that holds one 10x
output per sample (`data/donorA/outs/filtered_feature_bc_matrix/`, ...), and run
`python -m sctidy.pipeline analysis.pyp`:

```python
import anndata as ad
from sctidy.object_io import find_10x_sample_paths, load_10x_samples
from sctidy.sc_doublets import run_scdblfinder, remove_doublets
from sctidy.sc_qc_filter import run_qc_report
from sctidy.scanpy_workflow import normalize_log1p, select_highly_variable, scale_data
from sctidy.dimensionality import run_pca
from sctidy.sc_integration import run_harmony
from sctidy.sc_snn_clustering import build_snn_graph, find_snn_clusters, run_seurat_umap
from sctidy.sc_markers import find_all_markers
from sctidy.history import methods_text

# Module 1 - Load: every sample under data/ -> {sample_id: AnnData}
samples = load_10x_samples(find_10x_sample_paths("data"), species="human")

# Module 2 - Doublets: the same chain applied to each sample (batch processing)
def remove_sample_doublets(adata):
    return (adata
            >>> run_scdblfinder(source="layer:counts", library_column="sample_id")
            >>> remove_doublets())

cleaned = {sample: remove_sample_doublets(a) for sample, a in samples.items()}
merged = ad.concat(cleaned, index_unique="_", uns_merge="first")

# Module 3 - QC: per-sample MAD thresholds, before/after overview plots
qc = run_qc_report(merged, batch_column="sample_id")
cells = qc["obj_filtered"]

# Modules 4-6 - Normalise -> Harmony integration -> clustering, one >>> chain
result = (cells
    >>> normalize_log1p(source="layer:counts", layer="lognorm")
    >>> select_highly_variable(source="layer:lognorm", flavor="seurat", n_top_genes=2000)
    >>> scale_data(source="layer:lognorm", mask_var="highly_variable", allow_dense=True, max_value=10)
    >>> run_pca(source="layer:scaled", mask_var="highly_variable", n_comps=30)
    >>> run_harmony(batch_column="sample_id", backend="harmony_r", epsilon_harmony=1e-2)
    >>> build_snn_graph(reduction="pca_harmony", n_dims=30)
    >>> find_snn_clusters(resolutions=0.5)
    >>> run_seurat_umap(reduction="pca_harmony", dims=30))

# Module 7 - Marker genes per cluster
markers = find_all_markers(result, source="layer:lognorm", groupby="seurat_louvain_res_0_5")

# Methods paragraph with versions, parameters and references, from the recorded calls
print(methods_text(result))
```

- `run_harmony(backend="harmony_r", epsilon_harmony=1e-2)` uses the Python port
  of R harmony with the settings of Seurat `IntegrateLayers(method = HarmonyIntegration)`.
- `a >>> f(x=1)` means `f(a, x=1)`. In Jupyter/IPython, turn it on with
  `from sctidy.pipeline_interactive import enable_pipeline; enable_pipeline()`.
  In plain Python, write the calls nested or one per line instead.
- Swap a module by changing one line, e.g. `run_seurat_integration(...)` for
  Seurat CCA/RPCA instead of Harmony.
- ScTidy prints warnings when it has to assume something about your data, such
  as whether a layer really contains raw counts. Read them.

A complete runnable tutorial on synthetic data:
[examples/basic_mainline_workflow.ipynb](examples/basic_mainline_workflow.ipynb)
([step-by-step notes](docs/BASIC_MAINLINE.md)). More notebooks and scripts are in
[examples/](examples/).

### Coming from R / Seurat?

`ScTidyObject` gives you dplyr-style verbs on cell metadata:

```python
from sctidy.sc_tidy_object import ScTidyObject
obj = ScTidyObject(result)
obj.filter("nCount_RNA > 1000").count("sample_id", "seurat_louvain_res_0_5", prop=True)
```

See the [R → ScTidy cheat sheet](docs/TIDY_VERBS.md).

## What it can do

Each row links to the ScTidy guide and to the paper describing the original method.

| Task | ScTidy guide | Original method |
| --- | --- | --- |
| QC metrics and filtering | [CALCULATE_QC](docs/CALCULATE_QC.md), [FILTER_QC](docs/FILTER_QC.md) | Seurat ([Hao et al. 2024](https://doi.org/10.1038/s41587-023-01767-y)) |
| Empty-droplet calling | [DROPLET_CELL_CALLING](docs/DROPLET_CELL_CALLING.md) | EmptyDrops ([Lun et al. 2019](https://doi.org/10.1186/s13059-019-1662-y)) |
| Ambient RNA removal | [AMBIENT_RNA](docs/AMBIENT_RNA.md) | SoupX ([Young & Behjati 2020](https://doi.org/10.1093/gigascience/giaa151)) |
| Doublet detection | [SCRUBLET](docs/SCRUBLET.md), [SCDBLFINDER](docs/SCDBLFINDER.md) | Scrublet ([Wolock et al. 2019](https://doi.org/10.1016/j.cels.2018.11.005)); scDblFinder ([Germain et al. 2022](https://doi.org/10.12688/f1000research.73600.2)) |
| Normalisation (SCTransform) | [SPATIAL_SCT](docs/SPATIAL_SCT.md) | sctransform ([Hafemeister & Satija 2019](https://doi.org/10.1186/s13059-019-1874-1); [Choudhary & Satija 2022](https://doi.org/10.1186/s13059-021-02584-9)) |
| Batch integration | [HARMONY_INTEGRATION](docs/HARMONY_INTEGRATION.md), [SEURAT_INTEGRATION](docs/SEURAT_INTEGRATION.md), [FASTMNN](docs/FASTMNN.md) | Harmony ([Korsunsky et al. 2019](https://doi.org/10.1038/s41592-019-0619-0)); Seurat CCA ([Stuart et al. 2019](https://doi.org/10.1016/j.cell.2019.05.031)); MNN ([Haghverdi et al. 2018](https://doi.org/10.1038/nbt.4091)) |
| Clustering and UMAP | [CLUSTERING_WORKFLOW](docs/CLUSTERING_WORKFLOW.md) | Leiden ([Traag et al. 2019](https://doi.org/10.1038/s41598-019-41695-z)); UMAP ([McInnes et al. 2018](https://arxiv.org/abs/1802.03426)) |
| Marker genes | [MARKERS](docs/MARKERS.md) | Seurat `FindAllMarkers`; Scanpy ([Wolf et al. 2018](https://doi.org/10.1186/s13059-017-1382-0)) |
| Cell-type annotation | [SINGLER](docs/SINGLER.md), [REFERENCE_MAPPING](docs/REFERENCE_MAPPING.md) | SingleR ([Aran et al. 2019](https://doi.org/10.1038/s41590-018-0276-y)) |
| Trajectories | [MONOCLE2_PYTHON_CORE](docs/MONOCLE2_PYTHON_CORE.md), [MONOCLE3_STATISTICS](docs/MONOCLE3_STATISTICS.md) | Monocle 2 ([Qiu et al. 2017](https://doi.org/10.1038/nmeth.4402)); Monocle 3 ([Cao et al. 2019](https://doi.org/10.1038/s41586-019-0969-x)) |
| Gene regulatory networks | [REGULON_ANALYSIS](docs/REGULON_ANALYSIS.md) | SCENIC ([Aibar et al. 2017](https://doi.org/10.1038/nmeth.4463); [Van de Sande et al. 2020](https://doi.org/10.1038/s41596-020-0336-2)) |
| Cell–cell communication | [CELLCHAT](docs/CELLCHAT.md), [CELLPHONEDB](docs/CELLPHONEDB.md), [NICHENET](docs/NICHENET.md) | CellChat ([Jin et al. 2021](https://doi.org/10.1038/s41467-021-21246-9)); CellPhoneDB ([Efremova et al. 2020](https://doi.org/10.1038/s41596-020-0292-x)); NicheNet ([Browaeys et al. 2020](https://doi.org/10.1038/s41592-019-0667-5)) |
| Differential abundance | [MILO](docs/MILO.md) | Milo ([Dann et al. 2022](https://doi.org/10.1038/s41587-021-01033-z)) |
| Pseudobulk differential expression | [PSEUDOBULK_DESIGN](docs/PSEUDOBULK_DESIGN.md), [BULK_LIMMA](docs/BULK_LIMMA.md), [EDGER_QL](docs/EDGER_QL.md) | limma ([Ritchie et al. 2015](https://doi.org/10.1093/nar/gkv007)); edgeR ([Chen et al. 2025](https://doi.org/10.1093/nar/gkaf018)); DESeq2 ([Love et al. 2014](https://doi.org/10.1186/s13059-014-0550-8)) |
| Gene-set scoring and enrichment | [GSVA](docs/GSVA.md), [PRERANKED_GSEA](docs/PRERANKED_GSEA.md) | GSVA ([Hänzelmann et al. 2013](https://doi.org/10.1186/1471-2105-14-7)); fgsea ([Korotkevich et al. 2016](https://doi.org/10.1101/060012)) |
| Spatial deconvolution | [SPATIAL_RCTD](docs/SPATIAL_RCTD.md), [SPATIAL_WORKFLOW](docs/SPATIAL_WORKFLOW.md) | RCTD ([Cable et al. 2022](https://doi.org/10.1038/s41587-021-00830-w)) |
| FASTQ processing plans | [FASTQ_WORKFLOW](docs/FASTQ_WORKFLOW.md) | Cell Ranger / Space Ranger and other vendor tools (run externally) |

Every public function, its parameters and its return value:
[docs/FUNCTIONS.md](docs/FUNCTIONS.md).
How each port was checked against the original, with versions and tolerances:
[docs/VALIDATION.md](docs/VALIDATION.md).
Optional dependencies per feature: [docs/DEPENDENCIES.md](docs/DEPENDENCIES.md).

ScTidy builds on [Scanpy](https://doi.org/10.1186/s13059-017-1382-0) and
[anndata](https://doi.org/10.21105/joss.04371) from the
[scverse](https://doi.org/10.1038/s41587-023-01733-8) ecosystem.

## Citing

A paper describing ScTidy is in preparation. Until then, please cite this
repository (https://github.com/Aristotlest/ScTidy, with the version you used)
**and** the original papers of the methods you ran, listed in the table above.

## For developers

```bash
git clone https://github.com/Aristotlest/ScTidy.git && cd ScTidy
pip install ".[test,scanpy,plotting]"
python setup.py build_ext --inplace
python -B -m pytest -q tests/
```

R is only used by the tests that compare ScTidy with R; they are skipped when
`Rscript` is not available. Details: [docs/DEPENDENCIES.md](docs/DEPENDENCIES.md).

## License

GPL-3.0-or-later. Some bundled components carry their own licenses; see
[NOTICE.md](NOTICE.md), [licenses/](licenses/) and `sctidy/_vendor/` before
redistributing.
