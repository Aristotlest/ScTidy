"""R oracle-free checks for the CellChat communication dot plot."""
import unittest
import warnings
import numpy as np
import pandas as pd
from plotnine import ggplot
from sctidy.communication.cellchat_plotting import plot_cellchat_communication_dotplot


def table():
    return pd.DataFrame({
        'source': ['B', 'A', 'A', 'A', 'C'],
        'target': ['A', 'B', 'B', 'C', 'B'],
        'interaction_name': ['X', 'X', 'Y', 'X', 'Y'],
        'prob': [0.1, 0.5, 0.25, 0.9, 0.75],
        'pval': [0.001, 0.0, 0.5, 1e-4, 0.2],
    })


def scale(plot, kind):
    return next(s for s in plot.scales if type(s).__name__.startswith(kind))


class DotplotTests(unittest.TestCase):
    def test_requires_data_frame_and_columns(self):
        with self.assertRaisesRegex(TypeError, 'data frame'):
            plot_cellchat_communication_dotplot({'source': []})
        frame = table().drop(columns=['pval', 'prob'])
        with self.assertRaisesRegex(ValueError, 'Columns not found: prob, pval'):
            plot_cellchat_communication_dotplot(frame)
        with self.assertRaisesRegex(ValueError, 'Columns not found: custom'):
            plot_cellchat_communication_dotplot(table(), probability_column='custom')
        doubled = pd.concat([table(), table()], axis=1)
        with self.assertRaisesRegex(ValueError, 'columns must be unique'):
            plot_cellchat_communication_dotplot(doubled)
        with self.assertRaisesRegex(TypeError, 'column names must be strings'):
            plot_cellchat_communication_dotplot(table(), source_column=None)

    def test_missing_rows_dropped_with_warning(self):
        frame = table()
        frame.loc[1, 'prob'] = np.nan
        frame.loc[3, 'pval'] = np.nan
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            plot = plot_cellchat_communication_dotplot(frame)
        self.assertEqual([str(w.message) for w in caught],
                         ['Removed 2 rows with missing probability or p-value.'])
        self.assertNotIn(np.nan, plot.data['prob'])
        empty = frame.assign(prob=np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with self.assertRaisesRegex(ValueError, 'No rows left to plot'):
                plot_cellchat_communication_dotplot(empty)

    def test_pair_order_labels_and_interaction_levels(self):
        plot = plot_cellchat_communication_dotplot(table())
        pairs = plot.data['pair_label']
        self.assertEqual(list(pairs.cat.categories),
                         ['A → B', 'A → C', 'B → A', 'C → B'])
        self.assertTrue(pairs.cat.ordered)
        self.assertEqual(list(plot.data['pair_label'].astype(str)),
                         ['A → B', 'A → B', 'A → C', 'B → A', 'C → B'])
        self.assertEqual(list(plot.data['interaction'].cat.categories), ['X', 'Y'])
        self.assertTrue(plot.data['interaction'].cat.ordered)

    def test_neg_log10_p_floor_cap_and_size_limits(self):
        plot = plot_cellchat_communication_dotplot(table())
        values = plot.data['neg_log10_p'].to_numpy()
        np.testing.assert_allclose(values, [100.0, 0.3010299956639812, 4.0, 3.0,
                                            0.6989700043360187], rtol=0, atol=1e-12)
        np.testing.assert_allclose(plot.data['prob'].to_numpy(),
                                   [0.5, 0.25, 0.9, 0.1, 0.75], rtol=0, atol=0)
        size = scale(plot, 'scale_size_area')
        self.assertEqual(size.name, '-log10(P-value)')
        self.assertEqual(size.max_size, 6)
        self.assertEqual(tuple(size.limits), (0.0, 100.0))
        capped = plot_cellchat_communication_dotplot(table(), max_neg_log10_p=2)
        self.assertEqual(capped.data['neg_log10_p'].max(), 2.0)
        zero_p = table().assign(pval=[0.0] * 5)
        floored = plot_cellchat_communication_dotplot(zero_p)
        self.assertEqual(floored.data['neg_log10_p'].max(), 100.0)
        all_zero = plot_cellchat_communication_dotplot(table().assign(pval=[10.0] * 5))
        np.testing.assert_array_equal(all_zero.data['neg_log10_p'].to_numpy(),
                                      [-1.0] * 5)
        self.assertEqual(tuple(scale(all_zero, 'scale_size_area').limits), (0.0, 1.0))

    def test_fill_scale_and_midpoint(self):
        plot = plot_cellchat_communication_dotplot(table())
        fill = scale(plot, 'scale_fill_gradient2')
        self.assertEqual(fill.name, 'Probability')
        probe = lambda scale_: scale_.rescaler(np.array([0.5]), _from=(0.0, 1.0), to=(0, 1))[0]
        self.assertAlmostEqual(probe(fill), 0.75)
        median = scale(plot_cellchat_communication_dotplot(table(), color_midpoint=None),
                       'scale_fill_gradient2')
        self.assertAlmostEqual(probe(median), 0.5)
        custom = scale(plot_cellchat_communication_dotplot(table(), color_midpoint=0.4,
                                                           color_low='#0000FF',
                                                           color_mid='white', color_high='red'),
                       'scale_fill_gradient2')
        self.assertAlmostEqual(probe(custom), 0.5 + 0.5 * 0.1 / 0.6)

    def test_numeric_and_alpha_validation(self):
        frame = table()
        frame['prob'] = ['low', 'high', 'mid', 'mid', 'mid']
        with self.assertRaisesRegex(TypeError, 'prob must have a real numeric dtype'):
            plot_cellchat_communication_dotplot(frame)
        with self.assertRaisesRegex(TypeError, 'pval must have a real numeric dtype'):
            plot_cellchat_communication_dotplot(table().assign(pval=['a'] * 5))
        with self.assertRaisesRegex(ValueError, 'max_neg_log10_p must be finite real'):
            plot_cellchat_communication_dotplot(table(), max_neg_log10_p=0)
        for alpha in (0, 1.2):
            with self.assertRaisesRegex(ValueError, 'point_alpha'):
                plot_cellchat_communication_dotplot(table(), point_alpha=alpha)
        with self.assertRaisesRegex(ValueError, 'color_midpoint'):
            plot_cellchat_communication_dotplot(table(), color_midpoint=np.inf)

    def test_na_labels_and_custom_columns(self):
        frame = table()
        frame.loc[0, 'target'] = None
        frame.loc[2, 'interaction_name'] = None
        plot = plot_cellchat_communication_dotplot(frame)
        self.assertIn('B → NA', list(plot.data['pair_label'].astype(str)))
        self.assertIn('NA', list(plot.data['interaction'].astype(str)))
        renamed = table().rename(columns={'source': 'from', 'target': 'to',
                                          'interaction_name': 'lr', 'prob': 'p',
                                          'pval': 'q'})
        custom = plot_cellchat_communication_dotplot(
            renamed, source_column='from', target_column='to', interaction_column='lr',
            probability_column='p', p_value_column='q')
        self.assertEqual(list(custom.data['pair_label'].cat.categories),
                         ['A → B', 'A → C', 'B → A', 'C → B'])

    def test_returns_undrawn_ggplot_and_draws(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plot = plot_cellchat_communication_dotplot(table())
        self.assertIsInstance(plot, ggplot)
        fig = plot.draw()
        self.assertGreater(len(fig.axes), 0)
        plt.close(fig)



class ResultInputTests(unittest.TestCase):
    def result(self):
        interactions = table().rename(columns={'interaction_name': 'interaction_id', 'pval': 'p_value'})
        interactions['significant'] = [True, True, False, True, False]
        return {'interactions': interactions, 'provenance': {}}

    def test_result_dict_plots_its_significant_rows(self):
        result = self.result()
        before = result['interactions'].copy()
        direct = plot_cellchat_communication_dotplot(result)
        rows = result['interactions'].loc[result['interactions']['significant']]
        manual = plot_cellchat_communication_dotplot(rows, interaction_column='interaction_id',
                                                     p_value_column='p_value')
        self.assertIsInstance(direct, ggplot)
        pd.testing.assert_frame_equal(direct.data, manual.data)
        self.assertEqual(len(direct.data), 3)
        pd.testing.assert_frame_equal(result['interactions'], before)

    def test_result_dict_keeps_default_columns(self):
        with self.assertRaisesRegex(ValueError, 'column arguments are fixed.*p_value_column'):
            plot_cellchat_communication_dotplot(self.result(), p_value_column='p_value')


if __name__ == '__main__':
    unittest.main()
