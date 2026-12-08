# scTidy

scTidy is a Python toolkit for single-cell and spatial transcriptomics.
It works directly on [AnnData](https://anndata.readthedocs.io) objects and
provides Python versions of widely used R methods (Seurat, SoupX, scDblFinder,
Monocle, CellChat, limma, ...), each tested against the original R output.
You do not need R to use it.

> Status: pre-release (0.4.0). Linux, Python 3.12.

![scTidy architecture and workflow: software stack (top) with the tidy core on AnnData/Scanpy and three module domains; complete workflow (bottom) from fq.gz through counting tools to AnnData, the single-cell run as 13 steps or 6 integrated calls, with the optional SoupX and cell-cycle steps drawn dashed in place, and optional downstream analysis branches including trajectory, velocity, cell typing, cell-cell communication and differential expression, each box naming the scTidy function that runs the method](docs/images/architecture.png)

| What you get | Why it matters |
| --- | --- |
| R methods without R | Seurat, Monocle, CellChat and other R workflows run natively in Python, each checked by tests against one pinned R release (R 4.6.2, Bioconductor 3.24, Seurat 6.0.1). |
| One interface for every module | Every function takes an AnnData and returns a new AnnData, so steps chain without conversion code; results stay in standard AnnData slots that Scanpy can read. |
| Written for R and Python users | Seurat-ordered workflows with one snake_case name per step: `obj.find_all_markers(...)` is `find_all_markers(obj, ...)`; dplyr-style verbs on cell metadata and a `>>>` pipe share the same implementation. |
| One sample or many, step by step or in seven calls | The same calls handle one sample and many. Run the 13 steps one by one to inspect every result, or as seven module calls for pipelines ([quick starts](#quick-start)). |
| FASTQ to velocity in one pass | With STARsolo, spliced/unspliced counts are made during alignment and stored as layers of the object; velocity analysis never re-reads the BAM file. |
| Maintained ports of older tools | Scrublet, arboreto and pySCENIC (no PyPI release since 2020–2022) run in-process on Python 3.12 without their old dependencies; Monocle 2 runs without R. All are checked against the original code. |
| Clear method scope | The guides state what a method is for and what it is not evidence of (e.g. cell-level marker ranking vs replicate-level pseudobulk tests); inputs and platforms are named explicitly, never guessed from file names or `X`. |
| Results that do not depend on the machine | Calls run single-threaded; the PBMC3k workflow gave bitwise-identical results across thread settings, hash seeds and numba caches ([benchmark](benchmarks/e2e/README.md#invariance)). |
| A record of every call | `methods_text()` writes the Methods paragraph from the calls you actually made; the record is saved inside the h5ad file. |

## Install

```bash
conda create -n sctidy python=3.12
conda activate sctidy
```

From PyPI (release versions):

```bash
pip install "sctidy[all]"
```

From GitHub (latest code on `main`):

```bash
pip install "sctidy[all] @ git+https://github.com/Aristotlest/ScTidy.git"
```

One command installs every feature; there are no per-module installs to
remember. The PyPI wheel is prebuilt for Linux x86_64 with glibc 2.34 or newer
(Ubuntu 22.04, RHEL 9 and later). On other systems, and when installing from
GitHub, pip builds a small bundled C++ extension, so a C++ compiler is needed.

## Quick start

Import the package once. The main workflow functions are available from the
package root:

```python
import sctidy as st
```

scTidy is built from **modules** (load → doublets → QC → normalise →
integrate → cluster → markers). Each module takes an AnnData and returns a new
one, so modules chain with the `>>>` pipe operator, and the same chain can be
applied to every sample in a folder. Every call is recorded, and scTidy writes
the Methods paragraph for you.

### The 13 steps

The quick starts below run the same modules in this order. Each step takes an
AnnData and returns a new one, so any step can be swapped or skipped.

| # | Step | Function | Result |
| --- | --- | --- | --- |
| 1 | Load | `find_10x_sample_paths` + `load_10x_samples`, or `read_sc_object` for h5ad/RDS | AnnData with raw counts |
| 2 | Remove doublets | `run_scdblfinder` + `remove_doublets` (one call per sample or sample dict: `remove_doublets_scdblfinder`) | doublet scores and a filtered object |
| 3 | QC report | `run_qc_report` | before/after tables and overview plots |
| 4 | Normalise | `normalize_log1p` or `run_sctransform` | a log-normalised layer |
| 5 | Variable genes | `select_highly_variable` | `var['highly_variable']` |
| 6 | Scale | `scale_data` | a scaled layer for PCA |
| 7 | PCA | `run_pca` | `obsm['pca']` |
| 8 | Integrate | `run_harmony`, `run_seurat_integration` or `run_fastmnn` | a corrected embedding |
| 9 | Neighbor graph | `build_snn_graph` | an SNN graph |
| 10 | Cluster | `find_snn_clusters` | cluster labels in `obs` |
| 11 | Embed | `run_seurat_umap` | `obsm['X_umap']` |
| 12 | Markers | `find_all_markers` | a marker table per cluster |
| 13 | Methods text | `methods_text` | a Methods paragraph from the recorded calls |

Two **optional** steps fit into this order. All three quick starts below include
them in blocks marked `OPTIONAL`; delete a block to skip that step.

| After step | Optional step | Functions | Input | Output |
| --- | --- | --- | --- | --- |
| 3 (QC) | Ambient RNA correction (SoupX) | `estimate_ambient_profile` → `auto_estimate_ambient_contamination` → `correct_ambient_counts` (`sctidy.sc_ambient_rna`) | QC-filtered cells with raw counts in `layers["counts"]`; the unfiltered droplets of the same run (`outs/raw_feature_bc_matrix`); a first clustering of the cells | corrected integer counts written back to `layers["counts"]`; the contamination fraction per sample in `contamination["estimates"]` |
| 5 (variable genes) | Cell-cycle correction | `score_cell_cycle` (`sctidy.sc_cell_cycle`), then `scale_data(flavor="seurat", vars_to_regress=["S_Score", "G2M_Score"])` | log-normalised counts in `layers["lognorm"]`; human gene symbols (for mouse, pass `s_genes` and `g2m_genes`) | `obs["S_Score"]`, `obs["G2M_Score"]`, `obs["Phase"]`; the two scores are regressed out of `layers["scaled"]` |

If the counts come from `fastq_to_object(backend="cellranger")`, read the
unfiltered droplets of the same run with
`import_cellranger_result(run_dir, sample_id=..., matrix="raw")` from
`sctidy.fastq_workflow`. Its barcodes and genes match that object, so it can be
passed to `estimate_ambient_profile` directly.

### Start from FASTQ (optional)

If you start from `fq.gz` files instead of a count matrix, scTidy plans and
runs the vendor counting tool and reads its output into AnnData. The platform
is always stated explicitly; scTidy does not guess it from file names.

```python
import sctidy as st

upstream = st.run_omics_workflow(
    platform="single_cell",
    sample_id="donorA",
    output_dir="runs/",
    fastq_dir="fastq/donorA/",
    transcriptome="refdata-gex-GRCh38-2024-A",
    run=True,
    return_result=True,
)
adata = upstream["result"].adata
```

Several samples run one after another with `run_omics_workflow_batch`; every
sample is planned (FASTQs found, parameters checked) before the first one runs:

```python
batch = st.run_omics_workflow_batch(
    ["donorA", "donorB", "donorC"],   # FASTQs named donorA_S1_L001_R1_001.fastq.gz, ...
    platform="single_cell",
    output_dir="runs/",
    fastq_dir="fastq/",
    transcriptome="refdata-gex-GRCh38-2024-A",
    run=True,
    return_result=True,
)
adatas = {sid: r["result"].adata for sid, r in batch["samples"].items()}
```

| `platform` | Tool run by scTidy | Result in AnnData |
| --- | --- | --- |
| `"single_cell"` | Cell Ranger (or STARsolo via `fastq_to_object`) | counts; STARsolo adds spliced/unspliced layers |
| `"visium"`, `"visium_hd"` | Space Ranger | counts, spot/bin coordinates, images |
| `"stereoseq"` | SAW | counts per bin, coordinates |

With `run=False` (the default) you get the plan only, without running anything.
The vendor tools are installed separately; STAR-based runs need at least 32 GB
of memory. Details: [FASTQ_WORKFLOW](docs/FASTQ_WORKFLOW.md).

### Quick start 1 — one sample

Save this as `analysis.pyp` next to `data/donorA/outs/filtered_feature_bc_matrix/`
(plus `raw_feature_bc_matrix/` for the optional SoupX step) and run
`python -m sctidy.pipeline analysis.pyp`:

> **The `>>>` pipe.** `a >>> f(x=1)` means `f(a, x=1)`. It is not plain Python syntax:
> `python -m sctidy.pipeline <file>.pyp` handles it for scripts; in Jupyter/IPython, run
> `from sctidy.pipeline_interactive import enable_pipeline; enable_pipeline()` once first
> (otherwise you get `SyntaxError: invalid syntax`). In plain Python, write the calls
> nested or one per line instead.

```python
import sctidy as st
from sctidy.sc_ambient_rna import (
    auto_estimate_ambient_contamination,
    correct_ambient_counts,
    estimate_ambient_profile,
)
from sctidy.sc_cell_cycle import score_cell_cycle

samples = st.load_10x_samples(
    st.find_10x_sample_paths("data"),
    species="human",
)
obj = next(iter(samples.values()))  # {sample_id: sctidy_object}

obj = (
    obj
    >>> st.run_scdblfinder(
        source="layer:counts",
        library_column="sample_id",
    )
    >>> st.remove_doublets()
)  # sctidy_object in, sctidy_object out
qc = st.run_qc_report(obj)
cells = qc["obj_filtered"].adata  # obj_filtered is a sctidy_object

# ===== OPTIONAL: ambient RNA correction (SoupX) ===============================
# Input:  cells - QC-filtered AnnData, raw counts in layers["counts"]
#         data/donorA/outs/raw_feature_bc_matrix/ - all droplets of the same run
# Output: cells.layers["counts"] - corrected integer counts (replace the raw ones)
#         contamination["estimates"] - contamination fraction and its support
# Skip:   delete this block; step 4 then uses the uncorrected counts
raw = st.load_10x_samples(
    {"donorA": "data/donorA/outs/raw_feature_bc_matrix"},
    min_cells=0,
    min_features=0,
    add_qc_metrics=False,
    return_type="anndata",
)["donorA"][:, cells.var_names].copy()
first = (
    cells
    >>> st.normalize_log1p(source="layer:counts", layer="lognorm")
    >>> st.select_highly_variable(source="layer:lognorm", flavor="seurat", n_top_genes=2000)
    >>> st.scale_data(source="layer:lognorm", mask_var="highly_variable", allow_dense=True, max_value=10)
    >>> st.run_pca(source="layer:scaled", mask_var="highly_variable", n_comps=30)
    >>> st.build_snn_graph(reduction="pca", n_dims=30)
    >>> st.find_snn_clusters(resolutions=0.5)
)
cells.obs["first_cluster"] = first.obs["seurat_louvain_res_0_5"]
profile = estimate_ambient_profile(
    raw,
    source="layer:counts",
    capture_column="sample_id",
    raw_unfiltered=True,
    called_cells=cells.obs_names,
)
contamination = auto_estimate_ambient_contamination(
    cells,
    profile=profile,
    source="layer:counts",
    capture_column="sample_id",
    cluster_column="first_cluster",
)
print(contamination["estimates"])  # check `supported` before correcting
corrected = correct_ambient_counts(
    cells,
    profile=profile,
    contamination=contamination,
    source="layer:counts",
    capture_column="sample_id",
    cluster_column="first_cluster",
    round_to_int=True,
)
cells.layers["counts"] = corrected["corrected_counts"]
# ===== end of OPTIONAL ambient RNA correction =================================

result = (
    cells
    >>> st.normalize_log1p(
        source="layer:counts",
        target_sum=10000.0,
        layer="lognorm",
    )
    >>> st.select_highly_variable(
        source="layer:lognorm",
        flavor="seurat",
        n_top_genes=2000,
    )
    # ===== OPTIONAL: cell-cycle correction =====
    # Input:  layers["lognorm"], human gene symbols
    # Output: obs["S_Score"], obs["G2M_Score"], obs["Phase"]; the two scores
    #         are regressed out of layers["scaled"] by scale_data below
    # Skip:   delete score_cell_cycle and the two lines marked (cell cycle)
    >>> score_cell_cycle(
        source="layer:lognorm",
    )
    >>> st.scale_data(
        source="layer:lognorm",
        mask_var="highly_variable",
        allow_dense=True,
        max_value=10,
        flavor="seurat",  # (cell cycle)
        vars_to_regress=["S_Score", "G2M_Score"],  # (cell cycle)
    )
    >>> st.run_pca(
        source="layer:scaled",
        mask_var="highly_variable",
        n_comps=30,
    )
    >>> st.build_snn_graph(
        reduction="pca",
        n_dims=30,
    )
    >>> st.find_snn_clusters(
        resolutions=0.5,
    )
    >>> st.run_seurat_umap(
        reduction="pca",
        dims=30,
    )
)

markers = st.find_all_markers(
    result,
    source="layer:lognorm",
    groupby="seurat_louvain_res_0_5",
)
print(st.methods_text(result))
print(st.methods_text(session=True))  # includes the SoupX calls, which return tables
```

To skip either optional step, delete its `OPTIONAL` block. When you skip
the cell-cycle step, also delete the two `scale_data` lines marked
`(cell cycle)`. When you skip the SoupX step, the data folder only needs
`filtered_feature_bc_matrix/`.

### Quick start 2 — several samples

Save this as `analysis.pyp` next to a `data/` folder that holds one 10x
output per sample (`data/donorA/outs/filtered_feature_bc_matrix/`, ...; plus
`raw_feature_bc_matrix/` per sample for the optional SoupX step), and run
`python -m sctidy.pipeline analysis.pyp`:

```python
import anndata as ad
import sctidy as st
from sctidy.sc_ambient_rna import (
    auto_estimate_ambient_contamination,
    correct_ambient_counts,
    estimate_ambient_profile,
)
from sctidy.sc_cell_cycle import score_cell_cycle

# 1 - Load: every sample under data/ becomes one {sample_id: sctidy_object} dict
samples = st.load_10x_samples(
    st.find_10x_sample_paths("data"),
    species="human",
)


# 2 - Remove doublets: scDblFinder on each sample -> {sample_id: sctidy_object}
cleaned = st.remove_doublets_scdblfinder(
    samples,
    source="layer:counts",
    library_column="sample_id",
)

# 3 - QC on the sample dict: per-sample MAD thresholds, before/after plots
qc = st.run_qc_report(cleaned)  # qc["obj_filtered"]: {sample_id: sctidy_object}
cells = ad.concat(
    {sample: obj.adata for sample, obj in qc["obj_filtered"].items()},
    index_unique="_",
    uns_merge="first",
)

# ===== OPTIONAL: ambient RNA correction (SoupX), estimated per sample =========
# Input:  cells - QC-filtered merged AnnData, raw counts in layers["counts"]
#         data/<sample>/outs/raw_feature_bc_matrix/ - all droplets of each run
# Output: cells.layers["counts"] - corrected integer counts (replace the raw ones)
#         contamination["estimates"] - contamination fraction per sample
# Skip:   delete this block; steps 4-11 then use the uncorrected counts
raw = ad.concat(
    {
        sample: st.load_10x_samples(
            {sample: f"data/{sample}/outs/raw_feature_bc_matrix"},
            min_cells=0,
            min_features=0,
            add_qc_metrics=False,
            return_type="anndata",
        )[sample]
        for sample in samples
    },
    index_unique="_",
    uns_merge="first",
)[:, cells.var_names].copy()
first = (
    cells
    >>> st.normalize_log1p(source="layer:counts", layer="lognorm")
    >>> st.select_highly_variable(source="layer:lognorm", flavor="seurat", n_top_genes=2000)
    >>> st.scale_data(source="layer:lognorm", mask_var="highly_variable", allow_dense=True, max_value=10)
    >>> st.run_pca(source="layer:scaled", mask_var="highly_variable", n_comps=30)
    >>> st.build_snn_graph(reduction="pca", n_dims=30)
    >>> st.find_snn_clusters(resolutions=0.5)
)
cells.obs["first_cluster"] = first.obs["seurat_louvain_res_0_5"]
profile = estimate_ambient_profile(
    raw,
    source="layer:counts",
    capture_column="sample_id",
    raw_unfiltered=True,
    called_cells=cells.obs_names,
)
contamination = auto_estimate_ambient_contamination(
    cells,
    profile=profile,
    source="layer:counts",
    capture_column="sample_id",
    cluster_column="first_cluster",
)
print(contamination["estimates"])
corrected = correct_ambient_counts(
    cells,
    profile=profile,
    contamination=contamination,
    source="layer:counts",
    capture_column="sample_id",
    cluster_column="first_cluster",
    round_to_int=True,
)
cells.layers["counts"] = corrected["corrected_counts"]
# ===== end of OPTIONAL ambient RNA correction =================================

# 4-11 - Normalise, integrate, cluster and embed in one chain
result = (
    cells
    >>> st.normalize_log1p(
        source="layer:counts",
        layer="lognorm",
    )
    >>> st.select_highly_variable(
        source="layer:lognorm",
        flavor="seurat",
        n_top_genes=2000,
    )
    # ===== OPTIONAL: cell-cycle correction, scored per sample =====
    # Input:  layers["lognorm"], human gene symbols, obs["sample_id"]
    # Output: obs["S_Score"], obs["G2M_Score"], obs["Phase"]; the two scores
    #         are regressed out of layers["scaled"] by scale_data below
    # Skip:   delete score_cell_cycle and the two lines marked (cell cycle)
    >>> score_cell_cycle(
        source="layer:lognorm",
        split_column="sample_id",
    )
    >>> st.scale_data(
        source="layer:lognorm",
        mask_var="highly_variable",
        allow_dense=True,
        max_value=10,
        flavor="seurat",  # (cell cycle)
        vars_to_regress=["S_Score", "G2M_Score"],  # (cell cycle)
    )
    >>> st.run_pca(
        source="layer:scaled",
        mask_var="highly_variable",
        n_comps=30,
    )
    >>> st.run_harmony(
        batch_column="sample_id",
        backend="harmony_r",
        epsilon_harmony=1e-2,
    )
    >>> st.build_snn_graph(
        reduction="pca_harmony",
        n_dims=30,
    )
    >>> st.find_snn_clusters(
        resolutions=0.5,
    )
    >>> st.run_seurat_umap(
        reduction="pca_harmony",
        dims=30,
    )
)

# 12 - Marker genes per cluster
markers = st.find_all_markers(
    result,
    source="layer:lognorm",
    groupby="seurat_louvain_res_0_5",
)

# 13 - Methods paragraph with versions, parameters and references
print(st.methods_text(result))
print(st.methods_text(session=True))  # includes the SoupX calls, which return tables
```

To skip either optional step, delete its `OPTIONAL` block. When you skip
the cell-cycle step, also delete the two `scale_data` lines marked
`(cell cycle)`.

- `run_harmony(backend="harmony_r", epsilon_harmony=1e-2)` uses the Python port
  of R harmony with the settings of Seurat `IntegrateLayers(method = HarmonyIntegration)`.
- `a >>> f(x=1)` means `f(a, x=1)`; see the note above Quick start 1 for
  turning it on in Jupyter/IPython.
- Swap a module by changing one line, e.g. `st.run_seurat_integration(...)` for
  Seurat CCA/RPCA instead of Harmony.
- scTidy prints warnings when it has to assume something about your data, such
  as whether a layer really contains raw counts. Read them.

### Quick start 3 — seven calls for automation

The same run as seven module calls, for scripts and pipelines where every step
should use its standard settings. Each call composes the steps of the table
above with fixed arguments and records them:

| Call | Runs steps |
| --- | --- |
| `load_10x_samples` | 1 |
| `remove_doublets_scdblfinder` | 2 |
| `run_qc_report` (on the sample dict) | 3 |
| `remove_ambient_rna` (per sample; **optional**, defined in the script) | SoupX |
| `run_samples_integration` | merge, cell cycle (optional), 4–8 (Harmony) |
| `run_seurat_clustering` | 9–11 (resolutions 0.1 to 0.9) |
| `find_all_markers` | 12 |
| `methods_text` | 13 |

```python
import sctidy as st
from sctidy.sc_ambient_rna import (
    auto_estimate_ambient_contamination,
    correct_ambient_counts,
    estimate_ambient_profile,
)

samples = st.load_10x_samples(
    st.find_10x_sample_paths("data"),
    species="human",
    min_cells=0,  # keep every gene, so all samples share one gene set
)
cleaned = st.remove_doublets_scdblfinder(samples)  # {sample_id: sctidy_object}
filtered = {
    sample: obj.adata
    for sample, obj in st.run_qc_report(cleaned)["obj_filtered"].items()
}


# ===== OPTIONAL: ambient RNA correction (SoupX), per sample ===================
# Input:  filtered - {sample: QC-filtered AnnData}, raw counts in layers["counts"]
#         data/<sample>/outs/raw_feature_bc_matrix/ - all droplets of each run
# Output: filtered - the same dict, layers["counts"] replaced by corrected counts;
#         the contamination fraction of each sample is printed
# Skip:   delete this block
def remove_ambient_rna(sample, cells):
    raw = st.load_10x_samples(
        {sample: f"data/{sample}/outs/raw_feature_bc_matrix"},
        min_cells=0,
        min_features=0,
        add_qc_metrics=False,
        return_type="anndata",
    )[sample][:, cells.var_names].copy()
    # A first clustering of this sample; SoupX picks marker genes per cluster
    first = st.normalize_log1p(cells, source="layer:counts", layer="lognorm")
    first = st.select_highly_variable(first, source="layer:lognorm", flavor="seurat", n_top_genes=2000)
    first = st.scale_data(first, source="layer:lognorm", mask_var="highly_variable", allow_dense=True, max_value=10)
    first = st.run_pca(first, source="layer:scaled", mask_var="highly_variable", n_comps=30)
    first = st.build_snn_graph(first, reduction="pca", n_dims=30)
    first = st.find_snn_clusters(first, resolutions=0.5)
    cells = cells.copy()
    cells.obs["first_cluster"] = first.obs["seurat_louvain_res_0_5"]
    profile = estimate_ambient_profile(
        raw,
        source="layer:counts",
        capture_column="sample_id",
        raw_unfiltered=True,
        called_cells=cells.obs_names,
    )
    contamination = auto_estimate_ambient_contamination(
        cells,
        profile=profile,
        source="layer:counts",
        capture_column="sample_id",
        cluster_column="first_cluster",
    )
    print(contamination["estimates"])  # check `supported` before relying on it
    corrected = correct_ambient_counts(
        cells,
        profile=profile,
        contamination=contamination,
        source="layer:counts",
        capture_column="sample_id",
        cluster_column="first_cluster",
        round_to_int=True,
    )
    cells.layers["counts"] = corrected["corrected_counts"]
    return cells


filtered = {
    sample: remove_ambient_rna(sample, cells)
    for sample, cells in filtered.items()
}
# ===== end of OPTIONAL ambient RNA correction =================================

integrated = st.run_samples_integration(
    filtered,
    source="layer:counts",
    # OPTIONAL: cell-cycle correction. Input: layers["lognorm"], human gene
    # symbols. Output: obs["S_Score"], obs["G2M_Score"], obs["Phase"], scored
    # per sample and regressed out of layers["scaled"]. Skip: delete this line.
    run_cell_cycle=True,
)
clustered = st.run_seurat_clustering(
    integrated,
    reduction="pca_harmony",
    dims=30,
)
markers = st.find_all_markers(
    clustered,
    source="layer:lognorm",
    groupby="seurat_louvain_res_0_5",
)
print(st.methods_text(clustered))
print(st.methods_text(session=True))  # includes the SoupX calls, which return tables
```

`run_samples_integration` needs the same genes in every sample, hence
`min_cells=0` at loading. The SoupX block keeps every gene, so this still holds
after the correction. As in quick starts 1 and 2, doublets are removed before QC
(`remove_doublets_scdblfinder`); `run_samples_integration` itself does not remove
doublets.

Use the step-by-step version when you want to change a step; use this one when
the defaults fit and the run should be the same every time.

A complete runnable tutorial on synthetic data:
[examples/basic_mainline_workflow.ipynb](examples/basic_mainline_workflow.ipynb)
([step-by-step notes](docs/BASIC_MAINLINE.md)). More notebooks and scripts are in
[examples/](examples/).

### Coming from R / Seurat?

`sctidy_object` gives you dplyr-style verbs on cell metadata:

```python
import sctidy as st

obj = st.sctidy_object(result)
obj.filter("nCount_RNA > 1000").count("sample_id", "seurat_louvain_res_0_5", prop=True)
```

See the [R → scTidy cheat sheet](docs/TIDY_VERBS.md).

## What it can do

Each row links to the scTidy guide and to the paper describing the original method.

| Task | scTidy guide | Original method |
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

### Plotting

Plots are plotnine (ggplot-style) objects that follow the layout of the R
plotting code they port; nothing is shown or saved unless you call `.save()`.
Most plots come in two steps: `prepare_*` builds the plotting table from the
data, `plot_*` draws it, so the table can be checked or exported on its own.
The plotting functions are imported from their modules:

| Plot | Functions | Module |
| --- | --- | --- |
| QC distributions, cutoffs and before/after | `plot_qc_overview`, `plot_qc_metrics`, `plot_qc_scatter`, `prepare_qc_plots` | `sctidy.sc_qc_plotting` |
| UMAP by cluster, cell type or gene | `prepare_seurat_umap` → `plot_umap` | `sctidy.sc_embedding_plotting` |
| Any embedding, one feature, expression summaries, composition | `plot_embedding`, `plot_feature`, `plot_expression_summary`, `plot_composition` | `sctidy.visualization` |
| Dot plot (Seurat `DotPlot`) | `prepare_seurat_dotplot` → `plot_dotplot` | `sctidy.sc_dotplot` |
| Violin plots | `plot_expression_violin`, `plot_seurat_violin`, `plot_bulk_violin` | `sctidy.expression_violin` |
| Annotated expression heatmap | `plot_annotated_heatmap` | `sctidy.sc_annotated_heatmap` |
| Cell-type percentages per sample | `prepare_seurat_cell_type_percentage` → `plot_cell_type_percentage` | `sctidy.sc_composition_plotting` |
| Clustering across resolutions (clustree) | `plot_clustree_overlay` | `sctidy.sc_clustree_plotting` |
| Spatial spots and features | `prepare_seurat_spatial` → `plot_spatial` | `sctidy.sc_spatial_plotting` |
| Monocle 2 / 3 trajectories | `plot_monocle_trajectory`, `plot_monocle2_trajectory`, `plot_monocle3_trajectory` | `sctidy.monocle_trajectory_plotting` |
| Monocle 3 principal graph | `plot_monocle3_graph` | `sctidy.monocle3_trajectory` |
| Monocle 2 gene trends, heatmap, branch volcano | `plot_monocle2_gene_trends`, `plot_monocle2_heatmap`, `plot_monocle2_branch_volcano` | `sctidy.monocle2_plotting`, `sctidy.monocle2_heatmap`, `sctidy.monocle2_volcano_plotting` |
| Composition along pseudotime | `plot_monocle2_pseudotime_composition_breakpoints` | `sctidy.pseudotime_composition_plotting` |
| Time-course gene clusters (Mfuzz) | `plot_mfuzz_clusters`, `plot_mfuzz_fpc` | `sctidy.timecourse_plotting` |
| RNA velocity and cell fate | `plot_rna_velocity`, `plot_velocity_result`; `plot_cellrank_result` | `sctidy.velocity_analysis`; `sctidy.cellrank_analysis` |
| Regulon activity (SCENIC) | `plot_pyscenic_auc`, `plot_pyscenic_auc_by_group`, `plot_pyscenic_modules`, `plot_pyscenic_sample_diagnostics` | `sctidy.sc_regulon_auc_plotting`, `sctidy.sc_regulon_group_plotting`, `sctidy.sc_regulon_module_plotting`, `sctidy.sc_regulon_plotting` |
| Cell–cell communication | `plot_cellchat_communication_dotplot`; `plot_cellphonedb_interactions`; `plot_nichenet_ligand_target_heatmap` | `sctidy.sc_cellchat_plotting`; `sctidy.sc_cellphonedb`; `sctidy.sc_nichenet` |
| GSEA running score | `plot_preranked_gsea_gene` | `sctidy.gsea_plotting` |
| Gene–score correlation | `plot_gene_score_correlation` | `sctidy.gene_score_correlation_plotting` |

For example, after Quick start 3:

```python
from sctidy.sc_dotplot import plot_dotplot, prepare_seurat_dotplot
from sctidy.sc_embedding_plotting import plot_umap, prepare_seurat_umap
from sctidy.sc_qc_plotting import plot_qc_overview

plot_qc_overview(samples["donorA"]).save("qc_donorA.png", dpi=150)
umap = plot_umap(
    prepare_seurat_umap(
        clustered,
        reduction="umap",
        cell_type_column="seurat_louvain_res_0_5",
    )
)
umap.save("umap.png", width=6, height=6, dpi=150)
dots = plot_dotplot(
    prepare_seurat_dotplot(
        clustered,
        source="layer:lognorm",
        cell_type_column="seurat_louvain_res_0_5",
        features=["CD3E", "MS4A1", "LYZ", "NKG7", "PPBP"],
    )
)
dots.save("dotplot.png", width=6, height=4, dpi=150)
```

Arguments of every plotting function: [docs/FUNCTIONS.md](docs/FUNCTIONS.md).

Every public function, its parameters and its return value:
[docs/FUNCTIONS.md](docs/FUNCTIONS.md).
How each port was checked against the original, with versions and tolerances:
[docs/VALIDATION.md](docs/VALIDATION.md).
Packages used by each feature: [docs/DEPENDENCIES.md](docs/DEPENDENCIES.md).

scTidy builds on [Scanpy](https://doi.org/10.1186/s13059-017-1382-0) and
[anndata](https://doi.org/10.21105/joss.04371) from the
[scverse](https://doi.org/10.1038/s41587-023-01733-8) ecosystem.

## Citing

A paper describing scTidy is in preparation. Until then, please cite this
repository (https://github.com/Aristotlest/ScTidy, with the version you used)
**and** the original papers of the methods you ran, listed in the table above.

## For developers

```bash
git clone https://github.com/Aristotlest/ScTidy.git && cd ScTidy
pip install ".[all]"
python setup.py build_ext --inplace
python -B -m pytest -q tests/
```

R is only used by the tests that compare scTidy with R; they are skipped when
`Rscript` is not available. Details: [docs/DEPENDENCIES.md](docs/DEPENDENCIES.md).

## License

GPL-3.0-or-later. Some bundled components carry their own licenses; see
[NOTICE.md](NOTICE.md), [licenses/](licenses/) and `sctidy/_vendor/` before
redistributing.
