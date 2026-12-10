"""scTidy: tidy scientific analysis facades for native AnnData workflows.

The package itself is lightweight. Mainline functions are lazy exports, so
``import sctidy as st`` gives one entry point (``st.normalize_log1p(...)``),
while ``from sctidy import <submodule>`` still imports submodules explicitly;
heavy scientific dependencies load only when a name is first used.
"""

__version__ = '0.4.0'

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
    # Help
    'params': 'sctidy.function_params',
}

__all__ = ['__version__', *_LAZY_EXPORTS]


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
