"""add_velocity_layers_from_loom: velocyto loom counts matched to an existing object."""
import tempfile
import unittest
import warnings
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

import sctidy.trajectory.velocity_loom as velocity_loom
from sctidy.core.tidy_dict import sctidy_dict
from sctidy.core.tidy_object import sctidy_object
from sctidy.trajectory.velocity_loom import add_velocity_layers_from_loom, find_loom_paths

GENES = ['GAPDH', 'CD3E', 'MT-CO1', 'TBCE', 'TBCE', 'ACTB']          # velocyto keeps duplicates
ACCESSIONS = ['ENSG01', 'ENSG02', 'ENSG03', 'ENSG04', 'ENSG05', 'ENSG06']
TARGET_GENES = ['ACTB', 'GAPDH', 'TBCE', 'TBCE.1', 'CD3E', 'NOTINLOOM']  # R make.unique names
TARGET_IDS = ['ENSG06.4', 'ENSG01.3', 'ENSG04.1', 'ENSG05.1', 'ENSG02.1', 'ENSG99.1']
LOOM_ROW = {'ACTB': 5, 'GAPDH': 0, 'TBCE': 3, 'TBCE.1': 4, 'CD3E': 1}


def write_loom(path, sample, barcodes, layers, *, prefix=None, ambiguous=True):
    """velocyto run10x layout: genes x cells layers, CellID '<prefix>:<barcode>x'."""
    with h5py.File(path, 'w') as f:
        f['matrix'] = layers['spliced'] + layers['unspliced']
        group = f.create_group('layers')
        for key, value in layers.items():
            if key != 'ambiguous' or ambiguous:
                group[key] = value.astype(np.uint32)
        f.create_group('row_attrs')
        f['row_attrs/Gene'] = np.array(GENES, dtype='S')
        f['row_attrs/Accession'] = np.array([a + '.1' for a in ACCESSIONS], dtype='S')
        f.create_group('col_attrs')
        f['col_attrs/CellID'] = np.array([f'{prefix or sample}:{b}x' for b in barcodes], dtype='S')
        f.attrs['velocyto.__version__'] = '0.17.17'


class LoomFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        rng = np.random.default_rng(7)
        self.truth = {}
        for sample in ('S1', 'S2'):
            barcodes = [''.join(rng.choice(list('ACGT'), 16)) for _ in range(12)]
            layers = {k: rng.poisson(lam, (len(GENES), 12)) for k, lam in
                      (('spliced', 3), ('unspliced', 1), ('ambiguous', 0.3))}
            write_loom(self.dir / f'{sample}.loom', sample, barcodes, layers,
                       prefix=f'{sample}_possorted_genome_bam')
            self.truth[sample] = (barcodes, layers)
        self.looms = {s: str(self.dir / f'{s}.loom') for s in self.truth}

    def tearDown(self):
        self.tmp.cleanup()

    def target(self, style='prefix', keep=slice(2, 10)):
        """QC-filtered, Seurat-merged style object: a subset of the loom cells."""
        names, samples, origin = [], [], []
        for sample, (barcodes, _) in self.truth.items():
            for j in range(len(barcodes))[keep]:
                bc = barcodes[j]
                names.append({'prefix': f'{sample}_{bc}-1', 'suffix': f'{bc}-1_{sample}',
                              'colon': f'{sample}:{bc}-1', 'bare': f'{bc}-1'}[style])
                samples.append(sample)
                origin.append((sample, j))
        a = ad.AnnData(sparse.csr_matrix(np.ones((len(names), len(TARGET_GENES)))),
                       obs=pd.DataFrame({'sample_id': samples}, index=names),
                       var=pd.DataFrame({'gene_ids': TARGET_IDS}, index=TARGET_GENES))
        a.obsm['X_umap'] = np.arange(2 * len(names), dtype=float).reshape(-1, 2)
        self.origin = origin
        return sctidy_object(a)

    def expected(self, key):
        out = np.zeros((len(self.origin), len(TARGET_GENES)), dtype=np.int64)
        for r, (sample, j) in enumerate(self.origin):
            for c, gene in enumerate(TARGET_GENES):
                if gene in LOOM_ROW:
                    out[r, c] = self.truth[sample][1][key][LOOM_ROW[gene], j]
        return out

    def add(self, data, looms, **kwargs):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            return add_velocity_layers_from_loom(data, looms, **kwargs)


class AddVelocityLayersFromLoomTests(LoomFixture):
    def test_counts_match_for_each_cell_name_style(self):
        for style in ('prefix', 'suffix', 'colon'):
            with self.subTest(style=style):
                obj = self.target(style)
                out = self.add(obj, self.looms, layers=('spliced', 'unspliced', 'ambiguous'))
                self.assertIsInstance(out, sctidy_object)
                for key in ('spliced', 'unspliced', 'ambiguous'):
                    self.assertTrue(sparse.issparse(out.layers[key]))
                    self.assertEqual(out.layers[key].dtype, np.int64)
                    np.testing.assert_array_equal(out.layers[key].toarray(), self.expected(key))

    def test_object_is_otherwise_unchanged_and_input_untouched(self):
        obj = self.target()
        out = self.add(obj, self.looms)
        self.assertNotIn('spliced', obj.layers)
        self.assertIsNot(out.adata, obj.adata)
        np.testing.assert_array_equal(out.X.toarray(), obj.X.toarray())
        np.testing.assert_array_equal(out.obsm['X_umap'], obj.obsm['X_umap'])
        self.assertEqual(list(out.obs_names), list(obj.obs_names))
        self.assertEqual(list(out.var_names), list(obj.var_names))
        sources = out.uns['sctidy']['sources']
        self.assertEqual(sources['layer:spliced']['kind'], 'counts')
        record = out.results('velocity_loom')
        self.assertEqual(record['layers'], ['spliced', 'unspliced'])     # ambiguous only on request
        self.assertNotIn('ambiguous', out.layers)
        summary = record['summary']
        self.assertEqual(summary['loom_sample'].tolist(),
                         ['S1_possorted_genome_bam', 'S2_possorted_genome_bam'])
        self.assertEqual(summary['loom_bytes'].tolist(),
                         [Path(self.looms[s]).stat().st_size for s in ('S1', 'S2')])
        self.assertTrue(all(isinstance(v, str) and v.endswith('+00:00') for v in summary['loom_modified']))
        self.assertEqual(record['summary']['matched_cells'].tolist(), [8, 8])
        self.assertEqual(record['summary']['missing_genes'].tolist(), [1, 1])     # NOTINLOOM
        self.assertEqual(record['velocyto'][self.looms['S1']]['velocyto.__version__'], '0.17.17')

    def test_missing_genes_warn_and_are_zero(self):
        with self.assertWarnsRegex(UserWarning, 'genes were not found'):
            out = add_velocity_layers_from_loom(self.target(), self.looms)
        self.assertEqual(out.layers['spliced'][:, TARGET_GENES.index('NOTINLOOM')].nnz, 0)

    def test_accession_matching_drops_versions(self):
        obj = self.target()
        out = self.add(obj, self.looms, gene_attribute='Accession', var_column='gene_ids')
        np.testing.assert_array_equal(out.layers['spliced'].toarray(), self.expected('spliced'))

    def test_single_loom_and_anndata_input(self):
        obj = self.target('bare')
        single = obj.adata[obj.obs['sample_id'] == 'S1'].copy()
        del single.obs['sample_id']
        out = self.add(single, self.looms['S1'])
        self.assertIsInstance(out, sctidy_object)
        self.origin = [o for o in self.origin if o[0] == 'S1']
        np.testing.assert_array_equal(out.layers['unspliced'].toarray(), self.expected('unspliced'))

    def test_small_read_chunks_give_the_same_result(self):
        obj = self.target()
        every = ('spliced', 'unspliced', 'ambiguous')
        whole = self.add(obj, self.looms, layers=every)
        old = velocity_loom._CHUNK_ELEMENTS
        velocity_loom._CHUNK_ELEMENTS = 13          # one or two loom rows per read
        try:
            chunked = self.add(obj, self.looms, layers=every)
        finally:
            velocity_loom._CHUNK_ELEMENTS = old
        for key in ('spliced', 'unspliced', 'ambiguous'):
            np.testing.assert_array_equal(chunked.layers[key].toarray(), whole.layers[key].toarray())

    def test_method_and_history(self):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            out = self.target().add_velocity_layers_from_loom(self.looms)
        np.testing.assert_array_equal(out.layers['spliced'].toarray(), self.expected('spliced'))
        self.assertIn('add_velocity_layers_from_loom', ' '.join(out.get_history()['function']))

    def test_loom_without_ambiguous_layer(self):
        barcodes, layers = self.truth['S1']
        write_loom(self.dir / 'S1.loom', 'S1', barcodes, layers, ambiguous=False)
        out = self.add(self.target(), self.looms, layers=('spliced', 'unspliced', 'ambiguous'))
        self.assertNotIn('ambiguous', out.layers)
        self.assertEqual(out.results('velocity_loom')['layers'], ['spliced', 'unspliced'])

    def test_wrong_loom_for_a_sample_raises(self):
        swapped = {'S1': self.looms['S2'], 'S2': self.looms['S1']}
        with self.assertRaisesRegex(ValueError, r"given for sample 'S1' .* name sample\(s\) \['S2'\]"):
            self.add(self.target(), swapped)
        # CellIDs naming no key (velocyto run: BAM-file names) are matched by barcode only.
        barcodes, layers = self.truth['S2']
        write_loom(self.dir / 'other.loom', 'x', barcodes, layers, prefix='possorted_genome_bam_K3T9Q')
        with self.assertRaisesRegex(ValueError, r'only 0 of 8 cells .* found in the loom'):
            self.add(self.target(), {'S1': str(self.dir / 'other.loom'), 'S2': self.looms['S2']})

    def test_a_regenerated_loom_replaces_the_record_and_history_keeps_both(self):
        first = self.add(self.target(), self.looms)
        barcodes, layers = self.truth['S1']
        layers = {k: v * 2 for k, v in layers.items()}
        regenerated = self.dir / 'new' / 'S1.loom'
        regenerated.parent.mkdir()
        write_loom(regenerated, 'S1', barcodes, layers)
        again = self.add(first, {**self.looms, 'S1': str(regenerated)}, overwrite=True)
        record = again.results('velocity_loom')
        self.assertEqual(record['loom_files']['S1'], str(regenerated))
        self.assertEqual(record['summary']['loom_sample'].tolist()[0], 'S1')
        s1 = (again.obs['sample_id'] == 'S1').to_numpy()
        np.testing.assert_array_equal(again.layers['spliced'][s1].toarray(),
                                      2 * first.layers['spliced'][s1].toarray())
        calls = again.get_history()['function'].str.endswith('add_velocity_layers_from_loom')
        self.assertEqual(int(calls.sum()), 2)

    def test_existing_layers_need_overwrite(self):
        out = self.add(self.target(), self.looms)
        with self.assertRaisesRegex(FileExistsError, 'overwrite=True'):
            self.add(out, self.looms)
        again = self.add(out, self.looms, overwrite=True)
        np.testing.assert_array_equal(again.layers['spliced'].toarray(), self.expected('spliced'))

    def test_argument_validation(self):
        obj = self.target()
        cases = [
            (dict(loom_files={'S1': self.looms['S1']}), ValueError, 'belong to no loom sample'),
            (dict(loom_files={'S3': self.looms['S1'], 'S1': self.looms['S2']}), ValueError, "no cells of sample 'S3'"),
            (dict(loom_files=self.looms, sample_column='batch'), ValueError, 'not an obs column'),
            (dict(loom_files=self.looms, sample_column=None), ValueError, 'needs sample_column'),
            (dict(loom_files=str(self.dir / 'none.loom')), FileNotFoundError, 'not found'),
            (dict(loom_files=self.looms, gene_attribute='gene'), ValueError, 'gene_attribute'),
            (dict(loom_files=self.looms, layers=('spliced',)), ValueError, 'unspliced'),
            (dict(loom_files=self.looms, min_cell_fraction=0), ValueError, 'min_cell_fraction'),
            (dict(loom_files=self.looms, overwrite=1), TypeError, 'overwrite'),
            (dict(loom_files=[self.looms['S1']]), TypeError, 'loom_files'),
            (dict(loom_files={'S1': self.looms['S1'], 'S2': self.looms['S1']}), ValueError, 'same loom'),
        ]
        for kwargs, error, message in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(error, message):
                    kwargs = dict(kwargs)
                    self.add(obj, kwargs.pop("loom_files"), **kwargs)

    def test_cells_absent_from_the_loom_within_tolerance(self):
        obj = self.target(keep=slice(0, 12))
        a = obj.adata
        names = list(a.obs_names)
        names[0] = 'S1_' + 'A' * 16 + '-1'                      # not in the S1 loom
        a.obs_names = names
        out = self.add(sctidy_object(a), self.looms, min_cell_fraction=0.9)
        self.assertEqual(out.layers['spliced'][0].nnz, 0)
        self.assertEqual(out.results('velocity_loom')['missing_cell_ids'], [names[0]])

    def test_sample_dict_per_sample(self):
        whole = self.target()
        samples = sctidy_dict({s: sctidy_object(whole.adata[whole.obs['sample_id'] == s].copy())
                              for s in self.truth})
        out = {s: self.add(obj, self.looms[s]) for s, obj in samples.items()}
        merged = np.vstack([out[s].layers['spliced'].toarray() for s in self.truth])
        np.testing.assert_array_equal(merged, self.expected('spliced'))


class FindLoomPathsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def touch(self, relative):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'')
        return str(path.resolve())

    def test_run10x_layout_gives_folder_names(self):
        s1 = self.touch('S1/velocyto/S1.loom')
        s2 = self.touch('S2/velocyto/S2.loom')
        (self.root / 'S3' / 'outs').mkdir(parents=True)              # no loom: not a sample
        paths = find_loom_paths(self.root)
        self.assertIsInstance(paths, sctidy_dict)
        self.assertEqual(dict(paths), {'S1': s1, 'S2': s2})
        self.assertEqual(list(find_loom_paths(str(self.root), pattern='2$')), ['S2'])

    def test_flat_layout_gives_file_stems(self):
        s1 = self.touch('S1.loom')
        self.touch('notes.txt')
        self.assertEqual(dict(find_loom_paths(self.root)), {'S1': s1})

    def test_several_looms_for_one_sample_raise(self):
        self.touch('S1/velocyto/S1.loom')
        self.touch('S1/velocyto_v2/S1.loom')                          # regenerated next to the old
        with self.assertRaisesRegex(ValueError, r'several loom files per sample \(S1: .*S1.loom, .*S1.loom\)'):
            find_loom_paths(self.root)
        self.touch('S2.loom')
        self.touch('S2/velocyto/S2.loom')                             # both layouts
        with self.assertRaisesRegex(ValueError, 'S2: '):
            find_loom_paths(self.root, pattern='S2')

    def test_errors(self):
        with self.assertRaisesRegex(ValueError, 'no loom files'):
            find_loom_paths(self.root)
        with self.assertRaisesRegex(ValueError, 'existing directory'):
            find_loom_paths(self.root / 'missing')
        with self.assertRaisesRegex(TypeError, 'pattern'):
            find_loom_paths(self.root, pattern=1)

    def test_paths_feed_add_velocity_layers_from_loom(self):
        fixture = LoomFixture()
        fixture.setUp()
        try:
            for sample in fixture.truth:
                target = Path(fixture.tmp.name) / sample / 'velocyto' / f'{sample}.loom'
                target.parent.mkdir(parents=True)
                Path(fixture.looms[sample]).rename(target)
            out = fixture.add(fixture.target(), find_loom_paths(fixture.tmp.name))
            np.testing.assert_array_equal(out.layers['spliced'].toarray(), fixture.expected('spliced'))
        finally:
            fixture.tearDown()


if __name__ == '__main__':
    unittest.main()
