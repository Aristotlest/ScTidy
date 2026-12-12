"""scTidy: tidy scientific analysis facades for native AnnData workflows.

The package itself is lightweight. Mainline functions are lazy exports, so
``import sctidy as st`` gives one entry point (``st.normalize_log1p(...)``),
while ``from sctidy import <submodule>`` still imports submodules explicitly;
heavy scientific dependencies load only when a name is first used. The
``TYPE_CHECKING`` imports below list the same names for IDEs and type checkers.
"""

from typing import TYPE_CHECKING

__version__ = '0.5.3'

# Single entry point for the documented mainline; every name resolves lazily.
_LAZY_EXPORTS = {
    'sctidy_object': 'sctidy.sc_tidy_object',
    'sctidy_dict': 'sctidy.sc_tidy_dict',
    # Object input/output
    'run_omics_workflow': 'sctidy.fastq_workflow',
    'run_omics_workflow_batch': 'sctidy.fastq_workflow',
    'find_fastq_paths': 'sctidy.fastq_workflow',
    'fastq_to_object': 'sctidy.fastq_workflow',
    'find_sample_paths': 'sctidy.object_io',
    'find_loom_paths': 'sctidy.velocity_loom',
    'load_samples': 'sctidy.object_io',
    'read_sc_object': 'sctidy.object_io',
    'read_h5ad_dict': 'sctidy.object_io',
    'save_session': 'sctidy.session_io',
    'load_session': 'sctidy.session_io',
    'read_sc_objects': 'sctidy.object_io',
    'read_starsolo_velocity': 'sctidy.starsolo_workflow',
    # FASTQ and spatial entry points (plan_* returns the commands; run_* executes them)
    'plan_cellranger_workflow': 'sctidy.fastq_workflow',
    'run_cellranger_workflow': 'sctidy.fastq_workflow',
    'plan_starsolo_workflow': 'sctidy.starsolo_workflow',
    'read_visium': 'sctidy.spatial_io',
    'read_visium_hd': 'sctidy.spatial_io',
    'read_stereoseq': 'sctidy.spatial_io',
    'plan_visium_workflow': 'sctidy.spatial_fastq',
    'run_visium_workflow': 'sctidy.spatial_fastq',
    'import_visium_result': 'sctidy.spatial_fastq',
    'plan_visium_hd_workflow': 'sctidy.spatial_fastq',
    'run_visium_hd_workflow': 'sctidy.spatial_fastq',
    'import_visium_hd_result': 'sctidy.spatial_fastq',
    'plan_stereoseq_workflow': 'sctidy.spatial_fastq',
    'run_stereoseq_workflow': 'sctidy.spatial_fastq',
    'import_stereoseq_result': 'sctidy.spatial_fastq',
    # Gene identifiers
    'convert_gene_ids': 'sctidy.gene_annotation_db',
    'convert_gene_ids_to_symbol': 'sctidy.gene_annotation_db',
    # Doublets and QC
    'run_scdblfinder': 'sctidy.sc_doublets',
    'run_scrublet': 'sctidy.sc_doublets',
    'remove_doublets': 'sctidy.sc_doublets',
    'remove_doublets_scdblfinder': 'sctidy.sc_doublets',
    'remove_ambient_rna': 'sctidy.sc_ambient_workflow',
    'run_qc_report': 'sctidy.sc_qc_filter',
    # Normalisation, features, embedding and integration
    'normalize_log1p': 'sctidy.scanpy_workflow',
    'run_sctransform': 'sctidy.sc_sctransform',
    'select_highly_variable': 'sctidy.scanpy_workflow',
    'add_gene_positions': 'sctidy.gene_positions',
    'genes_on_chromosomes': 'sctidy.gene_positions',
    'sex_genes': 'sctidy.gene_positions',
    'scale_data': 'sctidy.scanpy_workflow',
    'run_pca': 'sctidy.dimensionality',
    'run_harmony': 'sctidy.sc_integration',
    'run_seurat_integration': 'sctidy.sc_seurat_integration',
    'run_fastmnn': 'sctidy.sc_fastmnn',
    # Graph, clustering and markers
    'build_neighbors': 'sctidy.dimensionality',
    'find_clusters': 'sctidy.dimensionality',
    'run_seurat_umap': 'sctidy.sc_snn_clustering',
    'find_all_markers': 'sctidy.sc_markers',
    # Pseudobulk and bulk differential expression
    'aggregate_pseudobulk': 'sctidy.sample_analysis',
    'run_pseudobulk_de': 'sctidy.differential_expression',
    'build_pseudobulk_design': 'sctidy.pseudobulk_design',
    'run_pseudobulk_design_de': 'sctidy.pseudobulk_design',
    'run_bulk_deseq2': 'sctidy.bulk_deseq2',
    'run_bulk_limma': 'sctidy.bulk_limma',
    'run_bulk_limma_design': 'sctidy.bulk_limma',
    'run_bulk_limma_expression': 'sctidy.bulk_limma',
    # One-call wrappers (each composes the steps above)
    'set_workflow': 'sctidy.sc_workflow',
    'get_workflow': 'sctidy.sc_workflow',
    'run_samples_integration': 'sctidy.sc_workflow',
    'run_samples_clustering': 'sctidy.sc_workflow',
    'rerun_umap': 'sctidy.sc_workflow',
    # Provenance
    'methods_text': 'sctidy.history',
    'tidy_records': 'sctidy.records',
    'summarize_cell_retention': 'sctidy.sc_qc_flags',
    'session_history': 'sctidy.history',
    'clear_session_history': 'sctidy.history',
    'set_history_recording': 'sctidy.history',
    # Help
    'params': 'sctidy.function_params',
}

__all__ = ['__version__', *_LAZY_EXPORTS]

if TYPE_CHECKING:
    # The same names for IDEs and type checkers, which do not run __getattr__.
    from sctidy.sc_tidy_object import sctidy_object as sctidy_object
    from sctidy.sc_tidy_dict import sctidy_dict as sctidy_dict
    from sctidy.fastq_workflow import run_omics_workflow as run_omics_workflow
    from sctidy.fastq_workflow import run_omics_workflow_batch as run_omics_workflow_batch
    from sctidy.fastq_workflow import find_fastq_paths as find_fastq_paths
    from sctidy.fastq_workflow import fastq_to_object as fastq_to_object
    from sctidy.object_io import find_sample_paths as find_sample_paths
    from sctidy.velocity_loom import find_loom_paths as find_loom_paths
    from sctidy.object_io import load_samples as load_samples
    from sctidy.object_io import read_sc_object as read_sc_object
    from sctidy.object_io import read_h5ad_dict as read_h5ad_dict
    from sctidy.session_io import save_session as save_session
    from sctidy.session_io import load_session as load_session
    from sctidy.object_io import read_sc_objects as read_sc_objects
    from sctidy.starsolo_workflow import read_starsolo_velocity as read_starsolo_velocity
    from sctidy.fastq_workflow import plan_cellranger_workflow as plan_cellranger_workflow
    from sctidy.fastq_workflow import run_cellranger_workflow as run_cellranger_workflow
    from sctidy.starsolo_workflow import plan_starsolo_workflow as plan_starsolo_workflow
    from sctidy.spatial_io import read_visium as read_visium
    from sctidy.spatial_io import read_visium_hd as read_visium_hd
    from sctidy.spatial_io import read_stereoseq as read_stereoseq
    from sctidy.spatial_fastq import plan_visium_workflow as plan_visium_workflow
    from sctidy.spatial_fastq import run_visium_workflow as run_visium_workflow
    from sctidy.spatial_fastq import import_visium_result as import_visium_result
    from sctidy.spatial_fastq import plan_visium_hd_workflow as plan_visium_hd_workflow
    from sctidy.spatial_fastq import run_visium_hd_workflow as run_visium_hd_workflow
    from sctidy.spatial_fastq import import_visium_hd_result as import_visium_hd_result
    from sctidy.spatial_fastq import plan_stereoseq_workflow as plan_stereoseq_workflow
    from sctidy.spatial_fastq import run_stereoseq_workflow as run_stereoseq_workflow
    from sctidy.spatial_fastq import import_stereoseq_result as import_stereoseq_result
    from sctidy.gene_annotation_db import convert_gene_ids as convert_gene_ids
    from sctidy.gene_annotation_db import convert_gene_ids_to_symbol as convert_gene_ids_to_symbol
    from sctidy.sc_doublets import run_scdblfinder as run_scdblfinder
    from sctidy.sc_doublets import run_scrublet as run_scrublet
    from sctidy.sc_doublets import remove_doublets as remove_doublets
    from sctidy.sc_doublets import remove_doublets_scdblfinder as remove_doublets_scdblfinder
    from sctidy.sc_ambient_workflow import remove_ambient_rna as remove_ambient_rna
    from sctidy.sc_qc_filter import run_qc_report as run_qc_report
    from sctidy.scanpy_workflow import normalize_log1p as normalize_log1p
    from sctidy.sc_sctransform import run_sctransform as run_sctransform
    from sctidy.scanpy_workflow import select_highly_variable as select_highly_variable
    from sctidy.gene_positions import add_gene_positions as add_gene_positions
    from sctidy.gene_positions import genes_on_chromosomes as genes_on_chromosomes
    from sctidy.gene_positions import sex_genes as sex_genes
    from sctidy.scanpy_workflow import scale_data as scale_data
    from sctidy.dimensionality import run_pca as run_pca
    from sctidy.sc_integration import run_harmony as run_harmony
    from sctidy.sc_seurat_integration import run_seurat_integration as run_seurat_integration
    from sctidy.sc_fastmnn import run_fastmnn as run_fastmnn
    from sctidy.dimensionality import build_neighbors as build_neighbors
    from sctidy.dimensionality import find_clusters as find_clusters
    from sctidy.sc_snn_clustering import run_seurat_umap as run_seurat_umap
    from sctidy.sc_markers import find_all_markers as find_all_markers
    from sctidy.sample_analysis import aggregate_pseudobulk as aggregate_pseudobulk
    from sctidy.differential_expression import run_pseudobulk_de as run_pseudobulk_de
    from sctidy.pseudobulk_design import build_pseudobulk_design as build_pseudobulk_design
    from sctidy.pseudobulk_design import run_pseudobulk_design_de as run_pseudobulk_design_de
    from sctidy.bulk_deseq2 import run_bulk_deseq2 as run_bulk_deseq2
    from sctidy.bulk_limma import run_bulk_limma as run_bulk_limma
    from sctidy.bulk_limma import run_bulk_limma_design as run_bulk_limma_design
    from sctidy.bulk_limma import run_bulk_limma_expression as run_bulk_limma_expression
    from sctidy.sc_workflow import set_workflow as set_workflow
    from sctidy.sc_workflow import get_workflow as get_workflow
    from sctidy.sc_workflow import run_samples_integration as run_samples_integration
    from sctidy.sc_workflow import run_samples_clustering as run_samples_clustering
    from sctidy.sc_workflow import rerun_umap as rerun_umap
    from sctidy.history import methods_text as methods_text
    from sctidy.records import tidy_records as tidy_records
    from sctidy.sc_qc_flags import summarize_cell_retention as summarize_cell_retention
    from sctidy.history import session_history as session_history
    from sctidy.history import clear_session_history as clear_session_history
    from sctidy.history import set_history_recording as set_history_recording
    from sctidy.function_params import params as params


def __getattr__(name):
    # PEP 562 lazy export; unknown names must raise AttributeError so that
    # ``from sctidy import <submodule>`` falls back to importing the submodule.
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    from importlib import import_module
    value = getattr(import_module(target), name)
    globals()[name] = value
    _register_pandas_methods()
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY_EXPORTS))


def _register_pandas_methods():
    # df.peek(): attached only once pandas is loaded, so the root import stays light.
    from sctidy._pandas_methods import register
    register()


# ``function.params()`` on every public function and method of the sctidy submodules.
from sctidy.function_params import _install as _install_params
_install_params()
del _install_params

_register_pandas_methods()
