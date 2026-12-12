"""Modified Bio-Babel alignment facade; see licenses/monocle3/ALIGNMENT-NOTICE.md.

Explicit embeddings, copy default, safe residual design; no R/package runtime.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sctidy.trajectory.monocle3_preprocessing import _prepare, _collision, _target, _embedding
from sctidy.trajectory.monocle2_models import _formula
from sctidy.trajectory._monocle3_mnn import reduced_mnn
from sctidy.core._api_utils import accepts_sctidy_object
from sctidy.core._api_utils import resolve_reduction
from sctidy.core._threads import single_threaded
from sctidy._utils.typing import Data

__all__ = ['align_monocle3_cds', 'reduced_mnn']


def _residual_subtract(coords, metadata, formula):
    """Subtract non-intercept OLS effects, retaining the fitted intercept.

    Full-rank, explicit intercept only: R align_cds drops column 1 regardless
    of its name. Reject no-intercept and aliased designs rather than silently
    assigning effects through a pseudoinverse. No dotted-name rewriting:
    quote non-Python names as Q("bg.300.loading"). Only referenced NA raises.
    """
    if not metadata.columns.is_unique:
        raise ValueError('metadata columns must be unique')
    # Drop unused categories, matching R drop.unused.levels=TRUE.
    meta = metadata.copy()
    for name in meta:
        if isinstance(meta[name].dtype, pd.CategoricalDtype):
            meta[name] = meta[name].cat.remove_unused_categories()
    try:
        design = _formula(formula, meta, False)
    except Exception as exc:
        raise ValueError(f'invalid residual formula/design: {exc}') from exc
    x = design.to_numpy(dtype=float)
    if len(design) != len(coords) or not design.index.equals(metadata.index):
        raise ValueError('residual design must preserve every cell in order')
    if not len(design.columns) or design.columns[0] != 'Intercept':
        raise ValueError('residual formula requires an intercept (~ 0 / ~ -1 unsupported)')
    rank = np.linalg.matrix_rank(x)
    if rank != x.shape[1] or len(x) <= rank:
        raise ValueError('residual design must have full column rank and positive residual df')
    beta = np.linalg.lstsq(x, coords, rcond=None)[0]
    cleaned = coords-x[:, 1:] @ beta[1:]
    return cleaned, dict(coefficients=beta, design_columns=list(design.columns),
        design_matrix=x, rank=int(rank), residual_df=len(x)-int(rank),
        intercept_retained=True, formula=formula)


@single_threaded
@accepts_sctidy_object
def align_monocle3_cds(data: Data, *, reduction, alignment_group=None, alignment_k=20,
              residual_model_formula_str=None, batch_order=None,
              output_key='X_monocle3_aligned', result_key='monocle3_alignment',
              inplace=False) -> Data:
    """Residual regression then exact sequential batchelor-style reducedMNN.

    At least one operation must be explicit. Original X/layers/PCA/metadata
    are preserved; existing result/output keys are never overwritten. Batch
    missingness is checked before conversion; no string coercion. No seed is
    needed: tree search and row-ID tie policy are deterministic and RNG-free.
    MNN uses k=alignment_k, ndist=3 and explicit or factor/sorted merge order.
    Restricted caller only, not the entire batchelor API. MNN correction can
    remove biology correlated with batch: assess design and lost_variance.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object``.
    reduction : required
        Lowercase reduction name of the embedding to align (e.g. ``'monocle3_pca'``).
    alignment_group : default None
        ``obs`` column with batch labels for MNN; missing labels are rejected. ``None`` skips MNN.
    alignment_k : default 20
        Number of nearest neighbors used to find mutual pairs.
    residual_model_formula_str : default None
        One-sided Patsy formula (e.g. ``'~ Q("bg.300.loading") + qc'``) of ``obs`` covariates to
        regress out; must include an intercept and have full column rank. ``None`` skips
        regression.
    batch_order : default None
        Explicit batch merge order; requires ``alignment_group``. ``None`` uses categorical level
        order, otherwise sorted labels.
    output_key : default 'X_monocle3_aligned'
        ``obsm`` key for the aligned coordinates.
    result_key : default 'monocle3_alignment'
        ``uns`` key for residual-fit and MNN merge diagnostics.
    inplace : default False
        If ``True``, write into ``data`` and return it; otherwise write into a copy.

    Returns
    -------
    AnnData (or ``sctidy_object``) with ``obsm[output_key]`` and ``uns[result_key]`` (keys
    ``embedding_key``, ``output_key``, ``alignment_group``, ``residual``, ``mnn``, ``backend``,
    ``schema_version``).

    Examples
    --------
    >>> from sctidy.trajectory.monocle3_alignment import align_monocle3_cds
    >>> aligned = align_monocle3_cds(adata, reduction='monocle3_pca', alignment_group='sample')
    """
    a = _prepare(data, inplace)
    _collision(a, obsm=[output_key], uns=[result_key])
    embedding_key = resolve_reduction(a, reduction)
    coords = _embedding(a, embedding_key)
    if len(coords) == 0:
        raise ValueError('alignment requires cells')
    if alignment_group is None and residual_model_formula_str is None:
        raise ValueError('provide alignment_group and/or residual_model_formula_str')
    if batch_order is not None and alignment_group is None:
        raise ValueError('batch_order requires alignment_group')
    residual = {}; mnn = {}
    if residual_model_formula_str is not None:
        coords, residual = _residual_subtract(coords, a.obs, residual_model_formula_str)
    if alignment_group is not None:
        if not isinstance(alignment_group, str) or alignment_group not in a.obs:
            raise ValueError('alignment_group must name an existing obs column')
        mnn = reduced_mnn(coords, a.obs[alignment_group], k=alignment_k,
                          batch_order=batch_order)
        coords = mnn.pop('corrected')
        # AnnData HDF5 cannot serialize a list of heterogeneous dictionaries.
        mnn['merges'] = {str(i): merge for i, merge in enumerate(mnn['merges'])}
    b = _target(a, inplace)
    b.obsm[output_key] = coords
    b.uns[result_key] = dict(embedding_key=embedding_key, output_key=output_key,
        alignment_group=alignment_group, residual=residual, mnn=mnn,
        backend='native-sequential-reducedMNN', schema_version='1.0')
    return b
