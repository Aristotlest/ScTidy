"""CellChat communication dot plot rendered from an existing long table."""
import warnings
import numpy as np
import pandas as pd
from sctidy._utils.tidy_table import _real_values as _numeric
from sctidy._utils.checks import _real
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy.core._threads import single_threaded

__all__ = ['plot_cellchat_communication_dotplot']


def _labels(values, name):
    """R ``as.character``: keep text as-is and render NA as the string "NA"."""
    if pd.api.types.is_bool_dtype(values.dtype) or pd.api.types.is_complex_dtype(values.dtype):
        raise TypeError(f'{name} must hold labels, not booleans or complex values')
    return values.astype(object).where(values.notna(), 'NA').astype(str).to_numpy()


def _is_cellchat_result(value):
    """True for the dict returned by ``infer_cellchat_communication``."""
    return (isinstance(value, dict) and isinstance(value.get('interactions'), pd.DataFrame)
            and isinstance(value.get('provenance'), dict)
            and {'source', 'target', 'interaction_id', 'prob', 'p_value', 'significant'}
            <= set(value['interactions']))


@single_threaded
def plot_cellchat_communication_dotplot(communication_table, *, source_column='source',
                                        target_column='target',
                                        interaction_column='interaction_name',
                                        probability_column='prob', p_value_column='pval',
                                        color_low='blue', color_mid='white',
                                        color_high='red', color_midpoint=0,
                                        max_neg_log10_p=100, point_alpha=0.8):
    """Dot plot of a long ligand-receptor communication table.

    One row is one source -> target communication. The x axis is the ordered
    source -> target pair, the y axis the interaction, point colour the
    communication probability and point area -log10(p-value) capped at
    ``max_neg_log10_p``; p = 0 is floored at the smallest positive double before
    the log. Rows with a missing probability or p-value are dropped with a
    warning. The function plots an existing table and does not infer
    communications, filter by significance, or save the figure.

    The ``infer_cellchat_communication`` result dict can be passed directly: its
    ``interactions`` rows with ``significant`` true (prob > 0 and p < the inference
    ``threshold``, the rows ``CellChat::subsetCommunication()`` returns by default) are
    plotted with ``interaction_id`` as the interaction and ``p_value`` as the p-value; the
    column arguments must then keep their defaults.

    Parameters
    ----------
    communication_table : required
        DataFrame of communications, or an ``infer_cellchat_communication`` result dict (see
        above); for example the long table from ``infer_cellchat_communication`` or
        ``CellChat::subsetCommunication()``. Column names must be unique; missing values are
        allowed in any column.
    source_column : default 'source'
        Column holding the source cell group.
    target_column : default 'target'
        Column holding the target cell group.
    interaction_column : default 'interaction_name'
        Column holding the ligand-receptor interaction label; levels are shown in alphabetical
        order.
    probability_column : default 'prob'
        Numeric column with the communication probability (real numeric dtype).
    p_value_column : default 'pval'
        Numeric column with the communication p-value; the size is ``min(-log10(max(pval, float64
        min)), max_neg_log10_p)``.
    color_low : default 'blue'
        Colour at and below ``color_midpoint`` of the probability gradient.
    color_mid : default 'white'
        Colour at ``color_midpoint``.
    color_high : default 'red'
        Colour at the maximum plotted probability.
    color_midpoint : default 0
        Finite real midpoint of the probability gradient, or ``None`` for the median of the plotted
        probabilities (default 0 keeps non-negative probabilities on the mid-high arm).
    max_neg_log10_p : default 100
        Positive cap of the size scale; -log10(p) above it is drawn at the cap.
    point_alpha : default 0.8
        Point transparency in (0, 1].

    Returns
    -------
    plotnine ``ggplot`` object (not drawn).

    Examples
    --------
    >>> from sctidy.communication.cellchat_plotting import plot_cellchat_communication_dotplot
    >>> fig = plot_cellchat_communication_dotplot(communication_table, interaction_column='interaction_name_2')
    """
    if _is_cellchat_result(communication_table):
        import inspect
        defaults = {name: parameter.default for name, parameter in
                    inspect.signature(plot_cellchat_communication_dotplot).parameters.items()
                    if name.endswith('_column')}
        given = dict(source_column=source_column, target_column=target_column,
                     interaction_column=interaction_column, probability_column=probability_column,
                     p_value_column=p_value_column)
        changed = sorted(name for name, value in given.items() if value != defaults[name])
        if changed:
            raise ValueError('column arguments are fixed for an infer_cellchat_communication '
                             'result; pass its interactions table to choose columns: '
                             + ', '.join(changed))
        interactions = communication_table['interactions']
        # CellChat::subsetCommunication() default: prob > 0 and p-value < thresh.
        communication_table = interactions.loc[interactions['significant'].astype(bool)]
        interaction_column, p_value_column = 'interaction_id', 'p_value'
    if not isinstance(communication_table, pd.DataFrame):
        raise TypeError('communication_table must be a data frame')
    if not communication_table.columns.is_unique:
        raise ValueError('communication_table columns must be unique')
    columns = (source_column, target_column, interaction_column, probability_column,
               p_value_column)
    for column in columns:
        if not isinstance(column, str):
            raise TypeError('column names must be strings')
    missing = [column for column in columns if column not in communication_table]
    if missing:
        raise ValueError('Columns not found: ' + ', '.join(missing))
    probability = _numeric(communication_table[probability_column], probability_column)
    p_value = _numeric(communication_table[p_value_column], p_value_column)
    max_neg_log10_p = _real(max_neg_log10_p, 'max_neg_log10_p', positive=True)
    point_alpha = _real(point_alpha, 'point_alpha', positive=True)
    if point_alpha > 1:
        raise ValueError('point_alpha must be in (0, 1]')
    if color_midpoint is not None:
        color_midpoint = _real(color_midpoint, 'color_midpoint')
    keep = ~(np.isnan(probability) | np.isnan(p_value))
    if not keep.all():
        warnings.warn(f'Removed {int((~keep).sum())} rows with missing probability or '
                      'p-value.', UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    if not keep.any():
        raise ValueError('No rows left to plot.')
    data = communication_table.loc[keep].copy(deep=True)
    data['_source_label'] = _labels(data[source_column], source_column)
    data['_target_label'] = _labels(data[target_column], target_column)
    data['_interaction_label'] = _labels(data[interaction_column], interaction_column)
    data = data.sort_values(['_source_label', '_target_label'], kind='stable')
    pair_label = (data['_source_label'] + ' → ' + data['_target_label']).to_numpy()
    probability = _numeric(data[probability_column], probability_column)
    p_value = _numeric(data[p_value_column], p_value_column)
    interaction = pd.Categorical(data['_interaction_label'],
                                 categories=sorted(set(data['_interaction_label'])),
                                 ordered=True)
    neg_log10_p = -np.log10(np.maximum(p_value, np.finfo(float).tiny))
    neg_log10_p = np.minimum(neg_log10_p, max_neg_log10_p)
    if color_midpoint is None:
        color_midpoint = float(np.median(probability))
    plot_data = pd.DataFrame({'pair_label': pd.Categorical(pair_label,
                                                           categories=list(dict.fromkeys(pair_label)),
                                                           ordered=True),
                              'interaction': interaction,
                              'prob': probability,
                              'neg_log10_p': neg_log10_p})
    from plotnine import (aes, element_text, geom_point, ggplot, labs,
                          scale_fill_gradient2, scale_size_area, theme)
    from sctidy.plotting._plotnine_compat import INK, theme_sctidy
    upper = float(neg_log10_p.max())
    return (ggplot(plot_data, aes(x='pair_label', y='interaction'))
            + geom_point(aes(size='neg_log10_p', fill='prob'), shape='o',
                         colour='black', alpha=point_alpha)
            + scale_size_area(name='-log10(P-value)', max_size=6,
                              limits=(0.0, upper if upper > 0 else 1.0))
            + scale_fill_gradient2(name='Probability', low=color_low, mid=color_mid,
                                   high=color_high, midpoint=color_midpoint)
            + theme_sctidy(base_size=12)
            + theme(axis_text_x=element_text(size=11, colour=INK, angle=45, hjust=1),
                    axis_text_y=element_text(size=11, colour=INK))
            + labs(x=None, y='Ligand-Receptor Interactions',
                   title='Cell-Cell Communication Network'))
