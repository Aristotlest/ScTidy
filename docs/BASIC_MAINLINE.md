# Basic mainline: step by step

This page explains [examples/basic_mainline_workflow.ipynb](../examples/basic_mainline_workflow.ipynb)
one step at a time. The notebook runs on synthetic data, so every cell finishes
in under a minute and every output is already saved in the file.

To run it yourself:

1. install scTidy ([README](../README.md#install));
2. open the notebook in Jupyter;
3. run the cells from top to bottom.

No download, reference genome or R installation is needed.

## What the synthetic data are

The first code cell builds 200 cells and 80 genes with two samples and two
planted expression programs (`gene0`-`gene7` and `gene8`-`gene15`). The sample
labels and the programs are crossed, so a cluster is not simply a sample.

Limits of the demo: it shows that the workflow runs and that each step returns
the expected object. It does not show biological accuracy, batch-removal
quality or behaviour on real data.

## Steps

| # | Call | What it returns | What to look at |
| --- | --- | --- | --- |
| 1 | `annotate_sc_features`, `calculate_qc` | the same object with `nCount_RNA`, `nFeature_RNA`, `pct_mt` in `obs` | the metric values per cell |
| 2 | `run_qc_report` | one dict: `obj_filtered`, summary and threshold tables, plots | `summary_table`: cells before and after filtering per sample |
| 3 | `run_scrublet`, `remove_doublets` | scores and calls, then the object without called doublets | how many cells each stage keeps |
| 4 | `normalize_log1p`, `select_highly_variable`, `scale_data` | new layers `lognorm` and `scaled`, and `var['highly_variable']` | the number of variable genes |
| 5 | `run_pca`, `run_harmony` | `obsm['X_pca']` and `obsm['X_pca_harmony']` | the embedding shapes |
| 6 | `build_neighbors(method='seurat')`, `find_clusters(method='seurat')`, `run_seurat_umap` | an SNN graph, cluster columns and `obsm['X_umap']` | cluster labels per sample |
| 7 | one `>>>` chain | the same normalisation and variable-gene result in one expression | that the shortcut matches step 4 |
| 8 | `find_all_markers` | one marker table for all clusters | the top genes of each cluster |
| 9 | `prepare_dotplot`, `plot_dotplot` | a dot-plot table and the figure | average expression and percent expressing |
| 10 | `methods_text` | a Methods paragraph and reference list | that parameters match the calls you made |
| 11 | `sctidy_object.count` | a table of cell counts per sample and cluster | the tidy-verb interface |

## Choices worth knowing

**Layers and sources.** Counts live in `layers['counts']`; every later call
states what it reads (`source='layer:counts'`, `source='layer:lognorm'`).
Nothing is guessed from `X`, and earlier layers are never overwritten.

**QC thresholds.** The notebook uses `fixed_thresholds` so the result is
reproducible. On real data, leave `fixed_thresholds=None` and `run_qc_report`
uses 4 median absolute deviations (`n_mads=4`) per sample.

**Doublets.** The demo uses Scrublet because the synthetic gene space is small
(80 genes, hence `n_prin_comps=5`). scTidy also provides the scDblFinder-style
model; compare [SCRUBLET.md](SCRUBLET.md) and [SCDBLFINDER.md](SCDBLFINDER.md).

**Integration.** Harmony corrects only the PCA embedding
(`X_pca_harmony`). Counts and `X_pca` remain available, and downstream steps
name the corrected embedding explicitly. A cleaner-looking UMAP is not
evidence that a batch effect was removed.

**Clustering and markers.** Resolutions 0.4 and 0.8 are computed in one call
and stored in separate columns. `find_all_markers(method='scanpy', ...)` is an
exploratory one-vs-rest ranking with per-sample support, not a replicate-aware
differential-expression test.

**Provenance.** Every call is recorded on the object, so `methods_text`
describes the analysis that actually ran, including parameters and versions.

## The same run in seven calls

The notebook calls every step so each result can be inspected. For scripts and
pipelines, the same analysis runs as seven module calls; each composes the steps
above with fixed arguments and records them in the history:

| Call | Steps of the table above |
| --- | --- |
| `load_samples` | input and 1 (QC metrics are added on load) |
| `remove_doublets_scdblfinder` | 3 (scDblFinder) |
| `run_qc_report` (on the sample dict) | 2 |
| `run_samples_integration` | merge, 4, 5 (Harmony) |
| `run_samples_clustering` | 6 |
| `find_all_markers` | 8 |
| `methods_text` | 10 |

`run_samples_integration` uses Seurat v3 variable
genes and Harmony with the Seurat `HarmonyIntegration` settings;
`run_samples_clustering` (Seurat route under the default `'sctidy'` workflow) computes resolutions 0.1 to 0.9. The code is
the [README quick start](../README.md#run-it).
Use the step-by-step calls when a step needs other settings.

## What this notebook leaves out

Annotation, subclustering, per-sample splitting, spatial data, trajectories,
velocity and regulon analysis each have their own notebook in
[examples/](../examples/). The same pattern applies: one call per step, explicit
inputs, a new object returned.

## How to run on your own data

Replace step 1 with the loader and keep the rest:

```python
import sctidy as st

samples = st.load_samples(
    st.find_sample_paths('data', platform='10x_chromium'),
    platform='10x_chromium',
    species='human',
)  # {sample_id: sctidy_object}; obj.adata is the AnnData
```

See the [README quick start](../README.md#run-it) for the full chain (one sample or many,
the same calls).

## Checks in the test suite

`tests/test_basic_mainline_notebook.py` runs the notebook code in one
namespace and checks the object structure, layer names, cluster columns and
marker table. It confirms that the tutorial executes; it does not confirm
biological results.
