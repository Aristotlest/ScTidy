"""run_rctd_list: independent slices sharing one reference and gene set."""
import unittest
import numpy as np
import pandas as pd
import anndata as ad
from sctidy.spatial.deconvolution import run_rctd, run_rctd_list
from tests.spatial.test_spatial_deconvolution import fixture, run


COMMON = dict(cell_type_column='type', reference_source='X', spatial_source='X',
              coordinate_key='spatial', library_column='lib', units='um')


def slices():
    r, a = fixture()
    b = a.copy()
    b.obs_names = [f't{i}' for i in range(b.n_obs)]
    b.obs['lib'] = 'L2'
    b.obsm['spatial'] = np.asarray(a.obsm['spatial']) + 100
    return r, a, b


class RCTDListTests(unittest.TestCase):
    def test_slices_match_standalone_calls(self):
        r, a, b = slices()
        before = [a.copy(), b.copy()]
        out = run_rctd_list(r, spatial_objects={'s1': a, 's2': b}, **COMMON)
        self.assertEqual(list(out), ['s1', 's2'])
        shared = list(a.var_names)
        for name, obj, lib in (('s1', a, 'L'), ('s2', b, 'L2')):
            want = run(r, obj, library=lib, genes=shared, random_seed=42)
            pd.testing.assert_frame_equal(out[name]['weights'], want['weights'])
            pd.testing.assert_frame_equal(out[name]['diagnostics'], want['diagnostics'])
            self.assertEqual(out[name]['fit'], want['fit'])
        for now, was in zip((a, b), before):
            self.assertEqual((now.X != was.X).nnz, 0)
            pd.testing.assert_frame_equal(now.obs, was.obs)

    def test_shared_genes_from_all_slices(self):
        r, a, b = slices()
        # keep 10 A-type genes (g0-g9) and 10 B-type genes (g15-g24): enough markers for both types
        keep = [f'g{i}' for i in list(range(10)) + list(range(15, 25))]
        b = b[:, keep].copy()
        out = run_rctd_list(r, spatial_objects=[a, b], **COMMON)
        self.assertEqual(list(out), ['slice1', 'slice2'])
        shared = [f'g{i}' for i in list(range(10)) + list(range(15, 25))]
        for name, obj, lib in (('slice1', a, 'L'), ('slice2', b, 'L2')):
            want = run(r, obj, library=lib, genes=shared, random_seed=42)
            pd.testing.assert_frame_equal(out[name]['weights'], want['weights'])
            self.assertEqual(out[name]['fit'], want['fit'])
        self.assertTrue(set(out['slice2']['fit']['regression_genes']).issubset(set(keep)))

    def test_slice_genes_missing_from_reference_are_dropped(self):
        # R build_rctd_reference(genes = shared) keeps intersect(shared, reference genes).
        r, a, b = slices()
        extra = ad.AnnData(np.ones((a.n_obs, 1)), obs=a.obs, var=pd.DataFrame(index=['only_spatial']))
        a2 = ad.concat([a, extra], axis=1, merge='first')
        a2.obsm['spatial'] = a.obsm['spatial']
        out = run_rctd_list(r, spatial_objects={'s1': a2}, **COMMON)
        want = run(r, a2, genes=list(a.var_names), random_seed=42)
        pd.testing.assert_frame_equal(out['s1']['weights'], want['weights'])
        r2 = r.copy()
        r2.var_names = [f'h{i}' for i in range(r2.n_vars)]
        with self.assertRaisesRegex(ValueError, 'present in the reference'):
            run_rctd_list(r2, spatial_objects={'s1': a}, **COMMON)

    def test_requested_gene_order_is_kept(self):
        r, a, b = slices()
        genes = ['g15', 'g0', 'g20', 'g1', 'g16', 'g2', 'g21', 'g3',
                 'g17', 'g4', 'g22', 'g5', 'g18', 'g6', 'g23', 'g7']
        out = run_rctd_list(r, spatial_objects={'s1': a}, genes=genes, **COMMON)
        want = run(r, a, genes=genes, random_seed=42)
        pd.testing.assert_frame_equal(out['s1']['weights'], want['weights'])
        self.assertEqual(out['s1']['fit'], want['fit'])
        self.assertTrue(set(out['s1']['fit']['regression_genes']).issubset(set(genes)))

    def test_no_shared_genes(self):
        r, a, b = slices()
        b = b.copy()
        b.var_names = [f'h{i}' for i in range(b.n_vars)]
        with self.assertRaisesRegex(ValueError, 'No genes are shared by all spatial slices.'):
            run_rctd_list(r, spatial_objects={'s1': a, 's2': b}, **COMMON)
        with self.assertRaisesRegex(ValueError, 'No genes are shared by all spatial slices.'):
            run_rctd_list(r, spatial_objects={'s1': a}, genes=['nope'], **COMMON)

    def test_library_selection_and_validation(self):
        r, a, b = slices()
        b.obs['lib'] = ['L2'] * 3 + ['L3'] * 3
        with self.assertRaisesRegex(ValueError, "'s2' contains 2 library values"):
            run_rctd_list(r, spatial_objects={'s1': a, 's2': b}, **COMMON)
        out = run_rctd_list(r, spatial_objects={'s1': a, 's2': b},
                            libraries={'s1': 'L', 's2': 'L3'}, **COMMON)
        want = run(r, b, library='L3', genes=list(a.var_names), random_seed=42)
        pd.testing.assert_frame_equal(out['s2']['weights'], want['weights'])
        self.assertTrue(out['s2']['weights'].loc[['t0', 't1', 't2']].isna().all().all())
        with self.assertRaisesRegex(ValueError, 'libraries has no entry for slice'):
            run_rctd_list(r, spatial_objects={'s1': a, 's2': b},
                          libraries={'s1': 'L'}, **COMMON)
        with self.assertRaisesRegex(ValueError, 'libraries names not in spatial_objects'):
            run_rctd_list(r, spatial_objects={'s1': a, 's2': b},
                          libraries={'s1': 'L', 's2': 'L3', 's3': 'L'}, **COMMON)
        with self.assertRaisesRegex(TypeError, 'libraries must be a mapping'):
            run_rctd_list(r, spatial_objects={'s1': a}, libraries=['L'], **COMMON)

    def test_object_and_column_validation(self):
        r, a, b = slices()
        with self.assertRaisesRegex(TypeError, 'mapping or sequence'):
            run_rctd_list(r, spatial_objects=a, **COMMON)
        with self.assertRaisesRegex(ValueError, 'at least one slice'):
            run_rctd_list(r, spatial_objects={}, **COMMON)
        with self.assertRaisesRegex(ValueError, 'names must be nonblank strings'):
            run_rctd_list(r, spatial_objects={'': a}, **COMMON)
        with self.assertRaisesRegex(TypeError, 'expected native AnnData'):
            run_rctd_list(r, spatial_objects={'s1': 5}, **COMMON)
        bad = dict(COMMON, library_column='missing')
        with self.assertRaisesRegex(ValueError, 'library_column must be present and complete'):
            run_rctd_list(r, spatial_objects={'s1': a}, **bad)
        nan = a.copy()
        nan.obs.loc['s0', 'lib'] = np.nan
        with self.assertRaisesRegex(ValueError, 'library_column must be present and complete'):
            run_rctd_list(r, spatial_objects={'s1': nan}, **COMMON)

    def test_return_type_forwarded(self):
        r, a, b = slices()
        out = run_rctd_list(r, spatial_objects=[a, b], return_type='both',
                            metadata_prefix='X_', **COMMON)
        for name in ('slice1', 'slice2'):
            self.assertEqual(set(out[name]), {'rctd', 'spatial'})
            self.assertIn('X_weight_A', out[name]['spatial'].obs)
        self.assertNotIn('X_weight_A', a.obs)


if __name__ == '__main__':
    unittest.main()
