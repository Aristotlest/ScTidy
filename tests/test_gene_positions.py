"""add_gene_positions / genes_on_chromosomes on a small synthetic GTF."""
import gzip
import tempfile
import unittest
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.gene_positions import add_gene_positions, genes_on_chromosomes
from sctidy.sc_tidy_object import ScTidyObject

GTF_LINES = [
    '#!genome-build GRCh38',
    'chr1\tHAVANA\tgene\t11869\t14409\t.\t+\t.\tgene_id "ENSG00000000001.5"; gene_name "GENEA";',
    'chr1\tHAVANA\ttranscript\t11869\t14409\t.\t+\t.\tgene_id "ENSG00000000001.5"; gene_name "GENEA";',
    'chrX\tHAVANA\tgene\t73820651\t73852753\t.\t-\t.\tgene_id "ENSG00000229807.13"; gene_name "XIST";',
    'chrY\tHAVANA\tgene\t2841602\t2867268\t.\t+\t.\tgene_id "ENSG00000129824.16"; gene_name "RPS4Y1";',
    'chrY\tHAVANA\tgene\t12904108\t12920478\t.\t+\t.\tgene_id "ENSG00000067048.17"; gene_name "DDX3Y";',
    'chr2\tHAVANA\tgene\t100\t200\t.\t+\t.\tgene_id "ENSG00000000002.1"; gene_name "DUP";',
    'chr3\tHAVANA\tgene\t300\t400\t.\t-\t.\tgene_id "ENSG00000000003.1"; gene_name "DUP";',
]
GENES = ['GENEA', 'RPS4Y1', 'XIST', 'DUP', 'NOVEL', 'DDX3Y']
IDS = ['ENSG00000000001', 'ENSG00000129824', 'ENSG00000229807', 'ENSG00000000002', 'ENSG00000999999',
       'ENSG00000067048']


def make_adata():
    x = sparse.csr_matrix(np.arange(4 * len(GENES), dtype=float).reshape(4, len(GENES)))
    var = pd.DataFrame({'gene_ids': IDS}, index=GENES)
    return ad.AnnData(x, obs=pd.DataFrame(index=[f'c{i}' for i in range(4)]), var=var)


class GenePositionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.gtf = Path(self.tmp.name) / 'genes.gtf'
        self.gtf.write_text('\n'.join(GTF_LINES) + '\n')

    def tearDown(self):
        self.tmp.cleanup()

    def add(self, a, **kwargs):
        options = dict(gtf=self.gtf, gtf_key='gene_name')
        options.update(kwargs)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            result = add_gene_positions(a, **options)
        return result, [str(w.message) for w in caught]

    def test_gene_name_match_copy_and_missing(self):
        a = make_adata()
        b, messages = self.add(a)
        self.assertIsNot(b, a)
        self.assertNotIn('chromosome', a.var)
        self.assertEqual(b.var['chromosome'].tolist(), ['chr1', 'chrY', 'chrX', None, None, 'chrY'])
        np.testing.assert_array_equal(b.var['start'], [11869, 2841602, 73820651, np.nan, np.nan, 12904108])
        np.testing.assert_array_equal(b.var['end'], [14409, 2867268, 73852753, np.nan, np.nan, 12920478])
        self.assertEqual(b.var['strand'].tolist(), ['+', '+', '-', None, None, '+'])
        self.assertTrue(any('1 gene(s) not in the GTF and 1 gene(s) with duplicated gene_name' in m
                            for m in messages))
        info = b.uns['gene_positions']
        self.assertEqual((info['matched'], info['unmatched'], info['ambiguous']), (4, 1, 1))
        self.assertEqual(info['gtf_key'], 'gene_name')
        self.assertIsNone(info['gene_column'])

    def test_gene_id_column_strips_ensembl_version_and_gzip(self):
        gz = Path(self.tmp.name) / 'genes.gtf.gz'
        with gzip.open(gz, 'wt') as handle:
            handle.write('\n'.join(GTF_LINES) + '\n')
        b, _ = self.add(make_adata(), gtf=gz, gtf_key='gene_id', gene_column='gene_ids')
        # gene_id is unique, so DUP genes on chr2 is positioned; only the novel ID is missing
        self.assertEqual(b.var['chromosome'].tolist(), ['chr1', 'chrY', 'chrX', 'chr2', None, 'chrY'])
        self.assertEqual(b.uns['gene_positions']['matched'], 5)

    def test_inplace_overwrite_and_sctidy_object(self):
        a = make_adata()
        b, _ = self.add(a, inplace=True)
        self.assertIs(b, a)
        with self.assertRaises(ValueError):
            add_gene_positions(a, gtf=self.gtf, gtf_key='gene_name')
        c, _ = self.add(a, gtf_key='gene_id', gene_column='gene_ids', overwrite=True)
        self.assertEqual(c.var.loc['DUP', 'chromosome'], 'chr2')
        obj = ScTidyObject(make_adata())
        result, _ = self.add(obj)
        self.assertIsInstance(result, ScTidyObject)
        self.assertEqual(result.adata.var.loc['XIST', 'chromosome'], 'chrX')
        self.assertNotIn('chromosome', obj.adata.var)

    def test_h5ad_round_trip(self):
        b, _ = self.add(make_adata())
        path = Path(self.tmp.name) / 'x.h5ad'
        b.write_h5ad(path)
        r = ad.read_h5ad(path)
        self.assertEqual(r.var['chromosome'].isna().tolist(), b.var['chromosome'].isna().tolist())
        self.assertEqual(genes_on_chromosomes(r, 'chrY'), ['RPS4Y1', 'DDX3Y'])

    def test_rejects_bad_inputs(self):
        a = make_adata()
        cases = [dict(gtf_key='gene'), dict(gtf_key=None), dict(gene_column='absent'),
                 dict(gene_column=0), dict(overwrite=1), dict(inplace='yes')]
        for case in cases:
            with self.subTest(case=case), self.assertRaises((ValueError, TypeError)):
                add_gene_positions(a, **{'gtf': self.gtf, 'gtf_key': 'gene_name', **case})
        with self.assertRaises(FileNotFoundError):
            add_gene_positions(a, gtf=Path(self.tmp.name) / 'missing.gtf', gtf_key='gene_name')
        exons = Path(self.tmp.name) / 'exons.gtf'
        exons.write_text(GTF_LINES[2] + '\n')
        with self.assertRaisesRegex(ValueError, "no 'gene' records"):
            add_gene_positions(a, gtf=exons, gtf_key='gene_name')
        nomatch = make_adata()
        nomatch.var_names = [f'Z{i}' for i in range(nomatch.n_vars)]
        with self.assertRaisesRegex(ValueError, 'no gene matched'), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            add_gene_positions(nomatch, gtf=self.gtf, gtf_key='gene_name')
        with self.assertRaises(TypeError):
            add_gene_positions(pd.DataFrame(), gtf=self.gtf, gtf_key='gene_name')
        self.assertNotIn('chromosome', a.var)

    def test_genes_on_chromosomes(self):
        b, _ = self.add(make_adata())
        self.assertEqual(genes_on_chromosomes(b, 'chrY'), ['RPS4Y1', 'DDX3Y'])
        self.assertEqual(genes_on_chromosomes(b, ['chrX', 'chrY']), ['RPS4Y1', 'XIST', 'DDX3Y'])
        self.assertEqual(genes_on_chromosomes(ScTidyObject(b), ('chrY',)), ['RPS4Y1', 'DDX3Y'])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            self.assertEqual(genes_on_chromosomes(b, 'Y'), [])
        self.assertTrue(any("no gene on ['Y']" in str(w.message) and 'chrY' in str(w.message) for w in caught))
        for bad in [[], [''], None, 1, ['chrY', None]]:
            with self.subTest(chromosomes=bad), self.assertRaises((ValueError, TypeError)):
                genes_on_chromosomes(b, bad)
        with self.assertRaisesRegex(ValueError, 'add_gene_positions'):
            genes_on_chromosomes(make_adata(), 'chrY')
        b.var['numeric'] = 1
        with self.assertRaises(ValueError):
            genes_on_chromosomes(b, 'chrY', column='numeric')


if __name__ == '__main__':
    unittest.main()
