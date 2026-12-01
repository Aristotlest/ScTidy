# Input datasets of the end-to-end benchmarks

No data are included in this repository. The table lists, for each input:

- the source as recorded in the local download records (`PROVENANCE.md` or checksum files) at the time of the
  runs, or "source not recorded" when no record exists;
- the sha256 of the files that were used;
- the size of the raw matrices.

Cell and gene counts were read from the files themselves (Matrix Market headers, HDF5 `shape`), unless the
table says otherwise.

| Dataset | Used by | Source (as recorded) | Files and sha256 | Size |
| --- | --- | --- | --- | --- |
| 10x PBMC3k (hg19) | D1, invariance | source not recorded | `pbmc3k_filtered_gene_bc_matrices.tar.gz` `847d6ebd9a1ec9a768f2be7e40ca42cbfe75ebeb6d76a4c24167041699dc28b5`; the runs read the extracted `filtered_gene_bc_matrices/hg19/` (`matrix.mtx`, `genes.tsv`, `barcodes.tsv`) | 32,738 genes x 2,700 barcodes (2,286,884 non-zeros); 13,714 features after `CreateSeuratObject(min.cells = 3, min.features = 200)` |
| Kang et al. 2018 ifnb, batch 2 (ctrl + IFN-beta stim) | D2, doublet truth, Kang 2018 | source not recorded (the file names are those of NCBI GEO series GSE96583) | `GSE96583_batch2.genes.tsv.gz` `93aa4e9b530ef9d6411ca129b416324c5cc1cc5a01a1fa6ed4f4a845480ed3ca`<br>`GSE96583_batch2.total.tsne.df.tsv.gz` `1d57e72e92ca8695250e88cc0f1c3fa8c0be1175d974f8b427c58f1274dc6c09`<br>`GSM2560248_2.1.mtx.gz` `32add28a0b3397d9ef3f220b7a6a55e98e60fe7b66fe48d0986d634df8ca0013`<br>`GSM2560248_barcodes.tsv.gz` `d58d8d55cbe4a12757207784b3bc9227bf200c9100ca15131176e9f8159c955e`<br>`GSM2560249_2.2.mtx.gz` `8aecc98a7ac4957bbc2570f87ebe8ce97332a5bcdbf557d40bd5aabfd287bdc5`<br>`GSM2560249_barcodes.tsv.gz` `9bb38e080dfae81036fbcd9902c6c6254a4466aa85f70705479be3b2d6679d55` | ctrl (GSM2560248): 35,635 genes x 14,619 barcodes; stim (GSM2560249): 35,635 x 14,446; metadata table: 29,065 labelled droplets (demuxlet 24,679 singlet, 3,169 doublet, 1,217 ambs) |
| Kang et al. 2018 Supplementary Table 1 (published DE) | Kang 2018 | recorded as Nature ESM MOESM4 of Kang et al. 2018, Nat Biotechnol 36:89, doi 10.1038/nbt.4042 (no URL recorded) | `Kang2018_SupplementaryTable1_DE.xlsx` (696,496 bytes) `a7e15a95495bc4632502929b66a1c61390bbedf40d90e3d8103eeb1c5e1b32e4` | 8 sheets (cell types), 5,879 rows, 3,055 unique Ensembl ids |
| 10x Visium mouse brain, sagittal anterior | D3 | source not recorded | `V1_Mouse_Brain_Sagittal_Anterior_filtered_feature_bc_matrix.h5` `56078d8d6fe6c13de248fdb1c518b691cdef78fb00021b659786b4a47c6656d5`<br>`V1_Mouse_Brain_Sagittal_Anterior_spatial.tar.gz` `5f41a803e2bd69fa4dfca6abc8fa2d4e0d76aeb6c72d7038a5fdcf9cc50a36f8` (the runs read the extracted `spatial/` directory) | 32,285 features x 2,695 spots |
| Allen mouse cortex SMART-Seq v4 (Tasic et al. 2018), GEO GSE115746 | D3 (RCTD reference) | downloaded 2026-11-29 from `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE115nnn/GSE115746/suppl/` | `GSE115746_cells_exon_counts.csv.gz` (334,672,246 bytes) `5693f546dde28680d49bd7bf1255d42b0f77901aec050b94d56e54be10c00648`<br>`GSE115746_complete_metadata_28706-cells.csv.gz` (501,614 bytes) `381cc4dd26898016d506394b4cfbcebab38ac88d2f512ccf98216a5487db5bd2` | genes x 23,178 cells (exon read counts, as recorded); metadata 28,706 rows including controls (as recorded). The reference that `d3_build_reference.py` derives from these files is documented in that script |
| 10x 1.3 million E18 mouse brain cells (Cell Ranger 1.3.0) | scaling | `https://cf.10xgenomics.com/samples/cell-exp/1.3.0/1M_neurons/1M_neurons_filtered_gene_bc_matrices_h5.h5` (downloaded and verified 2026-11-29) | `1M_neurons_filtered_gene_bc_matrices_h5.h5` (4,216,018,749 bytes) `255a36ee92de25cb3568faa2c27d31fe6d0db30f285c5c977be8d6245de14044` | 27,998 genes x 1,306,127 cells (group `mm10`); nested subsets of 10k, 25k, 50k, 100k and 200k cells built by `scaling/build_subsets.py` (seed 20261129) |

Check the sha256 values before a run (`sha256sum -c`). Treat downloaded files as untrusted data: the scripts
read them with standard readers only (scipy/h5py/pandas in Python with `-I`; `Read10X`, `rhdf5` and `readxl`
in R).
