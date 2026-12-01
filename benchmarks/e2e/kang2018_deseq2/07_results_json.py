# SPDX-License-Identifier: GPL-3.0-or-later
"""Write results.json: headline summary + the full assembled tables (results_tables.json).
usage: python -I -B 07_results_json.py REPRO_DIR SUPP_XLSX IFNB_DIR
  SUPP_XLSX = Kang2018_SupplementaryTable1_DE.xlsx; IFNB_DIR = directory with the six GSE96583 batch-2 files."""
import hashlib, json, sys
if sys.argv[1:2] in (['-h'], ['--help']) or len(sys.argv) - 1 != 3:  # usage guard (repository copy)
    print(__doc__)
    sys.exit(0 if sys.argv[1:2] in (['-h'], ['--help']) else 2)
rd, xlsx, ifnb = sys.argv[1], sys.argv[2], sys.argv[3]
t = json.load(open(f'{rd}/results_tables.json'))
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
inputs = [xlsx] + [f'{ifnb}/{f}' for f in [
    'GSE96583_batch2.genes.tsv.gz', 'GSE96583_batch2.total.tsne.df.tsv.gz', 'GSM2560248_2.1.mtx.gz',
    'GSM2560248_barcodes.tsv.gz', 'GSM2560249_2.2.mtx.gz', 'GSM2560249_barcodes.tsv.gz']]
summary = {
    'barcode_mapping': json.load(open(f'{rd}/data/pseudobulk_summary.json'))['mapping'],
    'singlets_used': {'ctrl': 12315, 'stim': 12352, 'paper': {'ctrl': 12138, 'stim': 12167}},
    'forensic_best': {'input': 'all droplets with a published cell label (singlet+doublet+ambs)', 'design': '~stim',
                      'betaPrior': True, 'size_factors': 'DESeq2 default (ratio)', 'match': 'approximate',
                      'baseMean_exact_rows': '5875/5879 (rel diff < 1e-6)', 'DESeq2': '1.54.0'},
    'C1_preregistered_singlet': t['singlet']['C1'], 'C2_preregistered_singlet': t['singlet']['C2'],
    'C1_alldroplets_secondary': t['alldroplets']['C1'], 'C2_alldroplets_secondary': t['alldroplets']['C2'],
    'c1_root_causes': ['PyDESeq2 0.5.4 poscounts uses only genes with log NZ-geometric-mean > 0 (R: all non-all-zero genes); '
                       'size factors differ (repro/poscounts_repro.*)',
                       'PyDESeq2 parametric dispersion trend did not converge in 4/8 cell types (singlet input) and fell back '
                       'to a mean trend; R DESeq2 1.54.0 fitted the parametric trend in all 8',
                       'ScTidy output is identical (rtol 1e-10) to direct PyDESeq2 with the same settings: wrapper faithful'],
    'edger_qlf_like_for_like': 'identical to R edgeR 5.0.0 (Jaccard 1.0 every cell type, max |dlog10 p| <= 2e-4)',
    'versions': {'R': '4.6.2', 'DESeq2': '1.54.0', 'edgeR': '5.0.0', 'qvalue': '2.46.0', 'readxl': '1.6.0',
                 'python': '3.12.16', 'sctidy': '0.1.0', 'pydeseq2': '0.5.4', 'anndata': '0.12.0', 'numpy': '2.2.6',
                 'scipy': '1.15.2', 'pandas': '2.3.1'},
    'sha256_inputs': {p: sha(p) for p in inputs},
}
json.dump({'summary': summary, **t}, open(f'{rd}/results.json', 'w'), indent=1, default=str)
