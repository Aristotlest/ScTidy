"""The package root exposes the documented mainline as lazy exports."""
import importlib
import subprocess
import sys
import unittest
from pathlib import Path

import sctidy


MAINLINE = {
    'sctidy_object': 'sctidy.sc_tidy_object',
    'sctidy_dict': 'sctidy.sc_tidy_dict',
    'run_omics_workflow': 'sctidy.fastq_workflow',
    'run_omics_workflow_batch': 'sctidy.fastq_workflow',
    'find_fastq_paths': 'sctidy.fastq_workflow',
    'fastq_to_object': 'sctidy.fastq_workflow',
    'find_sample_paths': 'sctidy.object_io',
    'load_samples': 'sctidy.object_io',
    'read_sc_object': 'sctidy.object_io',
    'run_scdblfinder': 'sctidy.sc_doublets',
    'run_scrublet': 'sctidy.sc_doublets',
    'remove_doublets': 'sctidy.sc_doublets',
    'remove_doublets_scdblfinder': 'sctidy.sc_doublets',
    'run_qc_report': 'sctidy.sc_qc_filter',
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
    'build_neighbors': 'sctidy.dimensionality',
    'find_clusters': 'sctidy.dimensionality',
    'run_seurat_umap': 'sctidy.sc_snn_clustering',
    'find_all_markers': 'sctidy.sc_markers',
    'run_samples_integration': 'sctidy.sc_workflow',
    'run_samples_clustering': 'sctidy.sc_workflow',
    'methods_text': 'sctidy.history',
    'tidy_records': 'sctidy.records',
    'summarize_cell_retention': 'sctidy.sc_qc_flags',
    'read_h5ad_dict': 'sctidy.object_io',
    'remove_ambient_rna': 'sctidy.sc_ambient_workflow',
    'save_session': 'sctidy.session_io',
    'load_session': 'sctidy.session_io',
    'read_sc_objects': 'sctidy.object_io',
    'read_starsolo_velocity': 'sctidy.starsolo_workflow',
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
    'convert_gene_ids': 'sctidy.gene_annotation_db',
    'convert_gene_ids_to_symbol': 'sctidy.gene_annotation_db',
    'aggregate_pseudobulk': 'sctidy.sample_analysis',
    'run_pseudobulk_de': 'sctidy.differential_expression',
    'build_pseudobulk_design': 'sctidy.pseudobulk_design',
    'run_pseudobulk_design_de': 'sctidy.pseudobulk_design',
    'run_bulk_deseq2': 'sctidy.bulk_deseq2',
    'run_bulk_limma': 'sctidy.bulk_limma',
    'run_bulk_limma_design': 'sctidy.bulk_limma',
    'run_bulk_limma_expression': 'sctidy.bulk_limma',
    'session_history': 'sctidy.history',
    'clear_session_history': 'sctidy.history',
    'set_history_recording': 'sctidy.history',
}


class TopLevelExportTests(unittest.TestCase):
    def test_mainline_names_are_exported(self):
        for name in MAINLINE:
            self.assertIn(name, sctidy.__all__)
            self.assertTrue(callable(getattr(sctidy, name)), name)

    def test_export_is_the_module_attribute(self):
        for name, module_name in MAINLINE.items():
            module = importlib.import_module(module_name)
            self.assertIs(getattr(sctidy, name), getattr(module, name), name)

    def test_unknown_attribute_raises(self):
        with self.assertRaises(AttributeError):
            sctidy.not_a_function

    def test_submodule_import_still_works(self):
        module = importlib.import_module('sctidy.sc_qc_filter')
        self.assertIs(module.run_qc_report, sctidy.run_qc_report)

    def test_root_import_loads_no_scientific_stack(self):
        code = ("import sys, sctidy\n"
                "assert 'scanpy' not in sys.modules, 'scanpy loaded eagerly'\n"
                "assert 'anndata' not in sys.modules, 'anndata loaded eagerly'\n"
                "print(sctidy.__version__)")
        root = Path(__file__).resolve().parents[1]
        done = subprocess.run([sys.executable, '-B', '-c', code], cwd=root,
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)


if __name__ == '__main__':
    unittest.main()
