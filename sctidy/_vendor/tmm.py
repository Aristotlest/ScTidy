"""Independent TMM implementations from published mathematical definitions.

SPDX-License-Identifier: MIT; no edgeR implementation code copied.
Ordinary TMM excludes one-sided positive singletons; TMMwsp pairs them.
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata


def validate_counts(counts):
    """Validate and copy a gene-by-sample DataFrame without changing its axes."""
    if not isinstance(counts, pd.DataFrame):
        raise TypeError('counts must be a DataFrame with gene/sample IDs')
    for axis in (counts.index, counts.columns):
        if len(axis) == 0 or axis.has_duplicates or any(not isinstance(x, str) or not x.strip() for x in axis):
            raise ValueError('axes must contain unique nonempty string IDs')
    if any(d.kind not in 'iuf' for d in counts.dtypes):
        raise ValueError('counts must be numeric, real and non-bool')
    values = counts.to_numpy(copy=True)
    if not np.isfinite(values).all() or (values < 0).any() or (values != np.floor(values)).any() or (values >= 2**53).any():
        raise ValueError('counts must be finite nonnegative integers below 2**53')
    if sum(map(int, values.ravel())) >= 2**53:
        raise ValueError('total count exceeds exact floating-point bound')
    if (values.sum(axis=0, dtype=float) <= 0).any():
        raise ValueError('zero library')
    return values.astype(float)


def filter_by_cpm(counts, *, min_cpm, min_samples):
    """Explicit CPM rule using unfiltered libraries, NOT edgeR filterByExpr."""
    values = validate_counts(counts)
    if isinstance(min_cpm, (bool, np.bool_)) or not isinstance(min_cpm, (int, float, np.number)) or not np.isfinite(min_cpm) or min_cpm <= 0:
        raise ValueError('min_cpm must be finite and positive')
    if isinstance(min_samples, (bool, np.bool_)) or not isinstance(min_samples, (int, np.integer)) or not 1 <= min_samples <= values.shape[1]:
        raise ValueError('min_samples must be an integer within sample count')
    mask = (values / values.sum(axis=0) * 1e6 >= min_cpm).sum(axis=1) >= min_samples
    if not mask.any():
        raise ValueError('all features filtered')
    return pd.Series(mask, index=counts.index, name='passed_filter')


def _auto_reference(values, sample_ids, method):
    active = values[np.any(values > 0, axis=1)]
    if method == 'TMMwsp':
        index = int(np.argmax(np.sqrt(active).sum(axis=0)))
        return sample_ids[index], 'auto_sqrt_sum'
    quartiles = np.quantile(active, .75, axis=0, method='linear') / values.sum(axis=0)
    if np.median(quartiles) < 1e-20:
        index, policy = int(np.argmax(np.sqrt(active).sum(axis=0))), 'auto_sqrt_sum'
    else:
        index, policy = int(np.argmin(np.abs(quartiles-quartiles.mean()))), 'auto_upper_quartile'
    return sample_ids[index], policy


def _tmmwsp_pair(obs, ref):
    positive_obs, positive_ref = obs > 0, ref > 0
    shared = positive_obs & positive_ref
    obs_pairs, ref_pairs = obs[shared], ref[shared]
    obs_single = np.sort(obs[positive_obs & ~positive_ref])[::-1]
    ref_single = np.sort(ref[positive_ref & ~positive_obs])[::-1]
    n_pairs = min(len(obs_single), len(ref_single))
    if n_pairs:
        obs_pairs = np.concatenate([obs_pairs, obs_single[:n_pairs]])
        ref_pairs = np.concatenate([ref_pairs, ref_single[:n_pairs]])
    return obs_pairs, ref_pairs, len(obs_single), len(ref_single), n_pairs


def _factor(obs, ref, lib_obs, lib_ref, trim_lfc, trim_sum, a_cutoff, method, do_weighting, reference_self=False):
    m_order = shrunk = None
    excluded_singletons = int(np.logical_xor(obs>0, ref>0).sum())
    if method == 'TMMwsp':
        obs, ref, obs_single, ref_single, n_pairs = _tmmwsp_pair(obs, ref)
    else:
        shared = (obs > 0) & (ref > 0)
        obs, ref = obs[shared], ref[shared]
        n_pairs, obs_single, ref_single = 0, 0, 0
    if not len(obs):
        if method == 'TMMwsp':
            return 0., {'status':'no_eligible_pairs','used':0,'paired_singletons':0,
                        'observed_singletons':obs_single,'reference_singletons':ref_single}
        if reference_self:
            return 0., {'status':'reference_self','used':0,'paired_singletons':0,
                        'observed_singletons':0,'reference_singletons':0,'excluded_singletons':excluded_singletons}
        raise ValueError('no common positive expression')
    left, right = obs/lib_obs, ref/lib_ref
    m = np.log2(left/right)
    # Preserve edgeR's method-specific A operation order: TMMwsp uses a
    # product before log2, which also determines exact tie ordering.
    a = .5*np.log2(left*right) if method == 'TMMwsp' else (np.log2(left)+np.log2(right))/2
    eligible = np.isfinite(m) & np.isfinite(a) & (a > a_cutoff)
    m, a, obs, ref = m[eligible], a[eligible], obs[eligible], ref[eligible]
    if not len(m):
        if method == 'TMMwsp':
            return 0., {'status':'no_eligible_pairs','used':0,'paired_singletons':n_pairs,
                        'observed_singletons':obs_single,'reference_singletons':ref_single}
        if reference_self:
            return 0., {'status':'reference_self','used':0,'paired_singletons':0,
                        'observed_singletons':0,'reference_singletons':0,'excluded_singletons':excluded_singletons}
        raise ValueError('no eligible M/A values')
    if np.max(np.abs(m)) < 1e-6:
        return 0., {'status':'near_zero_M_unity','used':len(m),
                    'paired_singletons':n_pairs,'observed_singletons':obs_single,
                    'reference_singletons':ref_single}
    if method == 'TMMwsp':
        # edgeR orders M ties by the shrunk M.
        shrunk = np.log2(((obs+.5)/(lib_obs+.5))/((ref+.5)/(lib_ref+.5)))
        m_order = np.lexsort((shrunk, m))
        lo_m, lo_a = int(np.floor(len(m)*trim_lfc)), int(np.floor(len(a)*trim_sum))
        keep_m, keep_a = np.zeros(len(m),bool), np.zeros(len(a),bool)
        keep_m[m_order[lo_m:len(m)-lo_m]] = True
        a_order = np.argsort(a, kind='stable')
        keep_a[a_order[lo_a:len(a)-lo_a]] = True
        selected = keep_m & keep_a
    else:
        selected=np.ones(len(m),dtype=bool)
        for scores, fraction in ((m,trim_lfc),(a,trim_sum)):
            ranks=rankdata(scores,method='average')
            edge=int(np.floor(len(scores)*fraction))
            selected &= (ranks>=edge+1)&(ranks<=len(scores)-edge)
    if not selected.any():
        raise ValueError('empty trimming intersection')
    if do_weighting and method == 'TMMwsp':
        variance=(lib_obs-obs)/lib_obs/obs+(lib_ref-ref)/lib_ref/ref
        weights=(1+1e-6)/(variance[selected]+1e-6)
        estimate=float(np.average(m[selected],weights=weights))
    elif do_weighting:
        variance=(lib_obs-obs)/lib_obs/obs+(lib_ref-ref)/lib_ref/ref
        if not np.all(np.isfinite(variance[selected])&(variance[selected]>0)):
            raise ValueError('nonpositive TMM variance')
        estimate=float(np.average(m[selected],weights=1/variance[selected]))
    else:
        estimate=float(np.mean(m[selected]))
    return estimate, {'status':'weighted','used':int(selected.sum()),
                      'paired_singletons':n_pairs,'observed_singletons':obs_single,
                      'reference_singletons':ref_single,'excluded_singletons':excluded_singletons}


def tmm_normalization(counts, *, reference_sample, trim_lfc=0.3, trim_sum=0.05,
                      a_cutoff=-1e10, method='TMM', do_weighting=True):
    """Return centered ordinary TMM or singleton-pairing TMMwsp factors.

    reference_sample=None applies edgeR automatic reference selection. Methods
    use exact total library sizes and preserve strict validation/rejection policy.
    """
    values=validate_counts(counts)
    if method not in {'TMM','TMMwsp'}:
        raise ValueError("method must be 'TMM' or 'TMMwsp'")
    if not isinstance(do_weighting,(bool,np.bool_)):
        raise ValueError('do_weighting must be boolean')
    reference_policy='explicit'
    if reference_sample is None:
        reference_sample,reference_policy=_auto_reference(values,counts.columns,method)
    if reference_sample not in counts.columns:
        raise ValueError('reference_sample must name an existing sample')
    for fraction in (trim_lfc,trim_sum):
        if isinstance(fraction,(bool,np.bool_)) or not isinstance(fraction,(int,float,np.number)) or not np.isfinite(fraction) or not 0<=fraction<.5:
            raise ValueError('trimming fractions must lie in [0, 0.5)')
    if isinstance(a_cutoff,(bool,np.bool_)) or not isinstance(a_cutoff,(int,float,np.number)) or not np.isfinite(a_cutoff):
        raise ValueError('a_cutoff must be finite')
    sizes=values.sum(axis=0)
    ref_index=counts.columns.get_loc(reference_sample)
    baseline=values[:,ref_index]
    logs=[]
    reports=[]
    for column,sample in enumerate(counts.columns):
        observed=values[:,column]
        estimate, details=_factor(observed,baseline,sizes[column],sizes[ref_index],
                                  trim_lfc,trim_sum,a_cutoff,method,do_weighting,
                                  reference_self=(column==ref_index))
        logs.append(estimate)
        reports.append({'sample':sample,'common_positive':int(((observed>0)&(baseline>0)).sum()),
                        'raw_log2_factor':estimate,**details})
    logs=np.asarray(logs)
    factors=np.exp2(logs-logs.mean())
    effective=sizes*factors
    if not np.all(np.isfinite(factors)&(factors>0)&np.isfinite(effective)&(effective>0)):
        raise ValueError('nonfinite normalization output')
    index=counts.columns.copy()
    return {'norm_factors':pd.Series(factors,index=index,name='norm_factor'),
            'effective_library_sizes':pd.Series(effective,index=index,name='effective_library_size'),
            'library_sizes':pd.Series(sizes,index=index,name='library_size'),
            'diagnostics':{'reference_sample':reference_sample,'reference_policy':reference_policy,
                           'method':method,'trim_lfc':trim_lfc,'trim_sum':trim_sum,
                           'a_cutoff':a_cutoff,'do_weighting':bool(do_weighting),
                           'no_overlap_policy':'raise for TMM; unity for TMMwsp',
                           'singleton_policy':'descending pairing' if method=='TMMwsp' else 'exclude; no pairing',
                           'samples':reports,'R_parity':False}}
