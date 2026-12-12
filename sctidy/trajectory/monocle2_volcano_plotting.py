"""Display existing Monocle2 branch comparison tables; never refit a model."""
import numpy as np
import pandas as pd
from sctidy._utils.checks import _real
from sctidy.core._threads import single_threaded
from sctidy.core.plot_data import _plot_data_decorator as plot_data


@plot_data
@single_threaded
def prepare_monocle2_branch_volcano(differential_result, group_1_name, group_2_name,
        *, highlighted_genes=None, fold_change_cutoff=1.5, adjusted_p_value_cutoff=.01,
        facet_column=None):
    """Keep original statistics; add display-only q and label-selection columns.

    Rows keep the input order (R plot_data). ``facet_column`` (R facet_column)
    names one column of nonmissing nonblank labels; ``facet_value`` then holds
    R factor levels (present categories or first appearance) for facet_wrap.

    q NA -> display q=1; q=0 -> float64 smallest NORMAL positive number,
    matching R double.xmin. significant/color_group are existing results,
    not recomputed from the display thresholds. Positive FC retains group1/group2.

    Parameters
    ----------
    differential_result : required
        DataFrame with unique columns including ``gene``, ``log2_fc`` (finite), ``fdr`` (in [0, 1]
        or NA), ``color_group``, ``significant`` (boolean), e.g. from ``compare_monocle2_states``
        or ``identify_monocle2_branch_genes``.
    group_1_name : required
        Group 1 name; ``color_group`` values must be ``'<group_1_name> (sig)'``, ``'<group_2_name>
        (sig)'`` or ``'Not significant'``.
    group_2_name : required
        Group 2 name (different non-empty string).
    highlighted_genes : default None
        Optional sequence of ``(gene, colour)`` pairs (valid matplotlib colours, unique genes)
        drawn as bold coloured labels.
    fold_change_cutoff : default 1.5
        Fold change (>= 1) used for label selection.
    adjusted_p_value_cutoff : default 0.01
        Value in (0, 1]; drawn as the horizontal reference line.
    facet_column : default None
        Optional column of non-missing, non-blank labels; adds ``facet_value`` for ``facet_wrap``.

    Returns
    -------
    DataFrame (copy of the input with the added columns); group names, thresholds, palette,
    highlights and facet column in ``.attrs``. For a user call it is a ``sctidy_plot_dict`` or
    ``sctidy_plot_table`` (see ``sctidy.core.plot_data``) with its plot functions as methods.

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_volcano_plotting import prepare_monocle2_branch_volcano
    >>> volcano_table = prepare_monocle2_branch_volcano(state_de, 'State_1', 'State_2', highlighted_genes=['GATA1', 'MPO'])
    """
    if not isinstance(differential_result,pd.DataFrame) or not differential_result.columns.is_unique:
        raise TypeError('differential_result must be a DataFrame with unique columns')
    required={'gene','log2_fc','fdr','color_group','significant'}
    if not required<=set(differential_result):raise ValueError('missing volcano result columns')
    if any(not isinstance(x,str) or not x for x in (group_1_name,group_2_name)) or group_1_name==group_2_name:
        raise ValueError('group_1_name and group_2_name must be different non-empty strings.')
    fc=_real(fold_change_cutoff,'fold_change_cutoff')
    cutoff=_real(adjusted_p_value_cutoff,'adjusted_p_value_cutoff')
    if fc<1 or not 0<cutoff<=1:raise ValueError('invalid FC/q thresholds')
    out=differential_result.copy(deep=True)
    if any(not isinstance(x,str) for x in out.gene):raise ValueError('gene must be nonmissing strings')
    from sctidy._utils.tidy_table import _real_values as _numeric
    x=_numeric(out.log2_fc,'log2_fc');q=_numeric(out.fdr,'fdr')
    if not np.isfinite(x).all() or ((q<0)|(q>1)).any():raise ValueError('FC must be finite; q in [0,1] or NA')
    if not pd.api.types.is_bool_dtype(out.significant) or out.significant.isna().any():
        raise ValueError('significant must contain nonmissing booleans')
    palette={f'{group_1_name} (sig)':'#d62728',f'{group_2_name} (sig)':'#1f77b4','Not significant':'#6B7280'}
    if not out.color_group.isin(palette).all():raise ValueError('color_group must match the specified group names or Not significant')
    highlights={}
    if highlighted_genes is not None:
        from matplotlib.colors import is_color_like
        if isinstance(highlighted_genes,(str,bytes,dict)):raise ValueError('highlighted_genes must contain gene/color pairs')
        for pair in highlighted_genes:
            if isinstance(pair,str) or len(pair)!=2 or not isinstance(pair[0],str) or not pair[0] or not is_color_like(pair[1]):
                raise ValueError('each highlight must contain a gene and valid color')
            if pair[0] in highlights:raise ValueError('duplicate highlighted gene')
            highlights[pair[0]]=pair[1]
    if facet_column is not None:
        from sctidy._utils.facets import _facet_factor
        if 'facet_value' in out and facet_column!='facet_value':
            raise ValueError('facet_value is the generated facet column; rename the input column')
        out['facet_value']=_facet_factor(out,facet_column).array
    out['plot_fdr']=np.maximum(np.where(np.isnan(q),1,q),np.finfo(float).tiny)
    out['neg_log10_fdr']=-np.log10(out.plot_fdr)
    out['label_selected']=out.significant & out.log2_fc.abs().gt(np.log2(fc)) & ~out.gene.isin(highlights)
    out['highlighted']=out.gene.isin(highlights)
    out.attrs.update(group_1_name=group_1_name,group_2_name=group_2_name,
        fold_change_cutoff=fc,adjusted_p_value_cutoff=cutoff,
        volcano_palette=palette,highlighted_genes=highlights,facet_column=facet_column)
    return out


@single_threaded
def plot_monocle2_branch_volcano(table):
    """Native plotnine with adjustText label repulsion, not R ggrepel identity.

    Parameters
    ----------
    table : required
        Result of ``prepare_monocle2_branch_volcano`` (uses its ``.attrs``).

    Returns
    -------
    plotnine ``ggplot`` object.

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_volcano_plotting import plot_monocle2_branch_volcano
    >>> fig = plot_monocle2_branch_volcano(volcano_table)
    """
    from plotnine import ggplot,aes,geom_point,scale_color_manual,labs,theme_bw,geom_vline,geom_hline,geom_text,facet_wrap
    # Fail on a missing backend rather than silently dropping label avoidance.
    import adjustText  # noqa: F401  (availability check)
    frame=table.copy(deep=True)
    g1=table.attrs['group_1_name'];g2=table.attrs['group_2_name']
    p=(ggplot(frame,aes('log2_fc','neg_log10_fdr',color='color_group'))
       +geom_point(alpha=.7,size=1.5)
       +scale_color_manual(values=table.attrs['volcano_palette'],name='Preference')
       +labs(x=f'log2 Fold Change ({g1} / {g2})',y='-log10 q-value')
       +theme_bw(base_size=12)
       +geom_vline(xintercept=0,linetype='dashed',color='black',alpha=.5)
       +geom_hline(yintercept=-np.log10(table.attrs['adjusted_p_value_cutoff']),linetype='dotted',color='black',alpha=.5))
    # Fixed iteration budget: bounded genuine text adjustment, no random jitter.
    labels=frame.loc[frame.label_selected]
    if len(labels):
        p=p+geom_text(labels,aes(label='gene'),size=8,adjust_text={'iter_lim':100,'arrowprops':{'arrowstyle':'-','color':'#808080'}})
    for gene,color in table.attrs['highlighted_genes'].items():
        rows=frame.loc[frame.gene.eq(gene)]
        if len(rows):p=p+geom_text(rows,aes(label='gene'),color=color,size=9,fontweight='bold',show_legend=False,
            adjust_text={'iter_lim':100,'arrowprops':{'arrowstyle':'-','color':color}})
    if table.attrs.get('facet_column') is not None:p=p+facet_wrap('~facet_value')
    return p
