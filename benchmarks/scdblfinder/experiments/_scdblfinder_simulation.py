# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 scTidy contributors
# Stable scDblFinder 1.20.2 rules, Germain et al. See licenses/scdblfinder/NOTICE.md.
"""Auditable sparse simulation mechanisms; internal v3 experiments, no public knobs."""
import itertools
import hashlib
import numpy as np
from scipy import sparse


def array_hash(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(a.dtype.str.encode()+str(a.shape).encode()+a.tobytes()).hexdigest()


def counts_clusters(x, seed):
    """Fixed real-only graph clustering; no annotation or simulated cell input."""
    from _scdblfinder import _select_features, _pca_normalize, _exact_neighbors
    from sklearn.decomposition import PCA
    import networkx as nx
    f = _select_features(x, 1352)
    z = _pca_normalize(x[:, f])
    dims = min(20, min(z.shape)-1)
    if dims < 1 or x.shape[0] < 3:
        return np.zeros(x.shape[0], dtype=int), {'fallback': 'insufficient_dimensions'}
    pcs = PCA(n_components=dims, svd_solver='arpack', random_state=int(seed)).fit_transform(z)
    d, nn = _exact_neighbors(pcs, min(15, len(pcs)-1), 1)
    graph = nx.Graph()
    graph.add_nodes_from(range(len(pcs)))
    for i in range(len(pcs)):
        for j, dist in zip(nn[i], d[i]):
            graph.add_edge(i, int(j), weight=float(1/(1+dist)))
    communities = nx.community.louvain_communities(graph, resolution=1., seed=int(seed))
    labels = np.empty(len(pcs), dtype=int)
    for c, group in enumerate(sorted(communities, key=min)):
        labels[list(group)] = c
    return labels, dict(method='real_only_PCA20_union15NN_Louvain_resolution1', seed=int(seed),
                        labels=labels.tolist(), sizes=np.bincount(labels).tolist(),
                        selected_features=f.tolist(), embedding_sha256=array_hash(pcs))


def trim_pools(x, clusters):
    totals = np.asarray(x.sum(axis=1)).ravel()
    pools = {}
    for c in np.unique(clusters):
        idx = np.flatnonzero(clusters == c)
        lo, hi = (0, totals[idx].max()) if len(idx)<10 else np.quantile(totals[idx], [.05,.95])
        pool = idx[(totals[idx]>0)&(totals[idx]>=lo)&(totals[idx]<=hi)]
        if len(pool):
            pools[int(c)] = pool
    return pools


def pair_quotas(pools, n):
    pairs = list(itertools.combinations(sorted(pools), 2))
    if not pairs:
        return pairs, np.empty(0, dtype=int)
    sizes = {c:len(pool) for c,pool in pools.items()}
    e = np.array([2*sizes[a]*sizes[b] for a,b in pairs], dtype=float)
    e *= n/e.sum()
    q = np.ceil(n*(e+5)/(e+5).sum()).astype(int)
    return pairs, q


def draw_pairs(pools, n, rng):
    pairs, quotas = pair_quotas(pools, n)
    a, b, origins, quota_log = [], [], [], []
    for (ca, cb), q in zip(pairs, quotas):
        aa = rng.choice(pools[ca], int(q), replace=q>len(pools[ca]))
        bb = rng.choice(pools[cb], int(q), replace=q>len(pools[cb]))
        seen = set()
        for i,j in zip(aa,bb):
            if (int(i),int(j)) in seen:
                continue
            seen.add((int(i),int(j)))
            a.append(int(i)); b.append(int(j)); origins.append([int(ca),int(cb)])
        quota_log.append(dict(origin=[int(ca),int(cb)], requested=int(q), actual=len(seen)))
    return np.array(a,dtype=int),np.array(b,dtype=int),origins,quota_log


def create_pairs(x, a, b, rng, clusters=None, adjust=.25, half=.25, resamp=.25):
    """Fix stable dropped single-adjust pair and output-order bugs intentionally."""
    n = len(a)
    totals = np.asarray(x.sum(axis=1)).ravel()
    f = np.full(n, .5)
    scale_a = np.ones(n); scale_b = np.ones(n)
    adjusted = rng.choice(n, int(np.rint(adjust*n)), replace=False)
    if len(adjusted):
        if clusters is None:
            raise ValueError('size adjustment requires clusters')
        medians = {c:float(np.median(totals[clusters==c])) for c in np.unique(clusters)}
        i,j = a[adjusted],b[adjusted]
        ma = np.array([medians[c] for c in clusters[i]])
        mb = np.array([medians[c] for c in clusters[j]])
        f[adjusted] = np.clip((totals[i]/(totals[i]+totals[j])+ma/(ma+mb))/2,.2,.8)
        norm = (totals[i]+totals[j])/(f[adjusted]*totals[i]+(1-f[adjusted])*totals[j])
        scale_a[adjusted] = f[adjusted]*norm
        scale_b[adjusted] = (1-f[adjusted])*norm
    out = (sparse.diags(scale_a)@x[a]+sparse.diags(scale_b)@x[b]).tocsr()
    hs = rng.choice(n, int(np.ceil(half*n)), replace=False) if half else np.empty(0,dtype=int)
    rs = hs if resamp==half else (rng.choice(n,int(np.ceil(resamp*n)),replace=False) if resamp else np.empty(0,dtype=int))
    scale = np.ones(n); scale[hs] = .5
    out = (sparse.diags(scale)@out).tocsr()
    for i in rs:
        sl = slice(out.indptr[i],out.indptr[i+1])
        out.data[sl] = rng.poisson(out.data[sl])
    if not resamp:
        out.data = np.rint(out.data)
    out.eliminate_zeros()
    return out, dict(adjusted_indices=adjusted.tolist(), half_indices=hs.tolist(),
                     poisson_indices=rs.tolist(), raw_contribution=f.tolist(),
                     parent_scale_a=scale_a.tolist(),parent_scale_b=scale_b.tolist())


def metacells(x, pools, rng, number=2, cap=30):
    rows, labels, members = [], [], []
    for c,pool in sorted(pools.items()):
        for _ in range(number):
            w = rng.choice(pool,min(int(np.ceil(.6*len(pool))),cap),replace=False)
            rows.append(sparse.csr_matrix(x[w].sum(axis=0)/len(w)))
            labels.append(c); members.append(w.tolist())
    return sparse.vstack(rows,format='csr'), np.array(labels), members


def cluster_simulate(x,n,rng,clusters):
    pools = trim_pools(x,clusters)
    if len(pools)<2:
        from _scdblfinder import _simulate
        out,a,b = _simulate(x,n,rng,None)
        return out,dict(kind=['random_fallback']*len(a),parents=[[int(i),int(j)] for i,j in zip(a,b)],
                        origins=[None]*len(a),fallback='fewer_than_two_positive_clusters', requested=n)
    has_meta = len(pools)>=3
    a,b,origins,quota = draw_pairs(pools,int(np.ceil(.9*n)) if has_meta else n,rng)
    out,ordinary = create_pairs(x,a,b,rng,clusters=clusters)
    kinds = ['ordinary']*len(a)
    parents = [[int(i),int(j)] for i,j in zip(a,b)]
    details = dict(ordinary=ordinary,ordinary_quotas=quota,trimmed_pools={str(c):w.tolist() for c,w in pools.items()})
    blocks=[out]
    if has_meta:
        meta,cl,members = metacells(x,pools,rng)
        mpools={c:np.flatnonzero(cl==c) for c in np.unique(cl)}
        aa,bb,oo,qq = draw_pairs(mpools,int(np.ceil(.1*n)),rng)
        mm,md = create_pairs(meta,aa,bb,rng,clusters=cl,adjust=0,half=0,resamp=1)
        blocks.append(mm);origins.extend(oo);kinds.extend(['metacell']*len(aa))
        parents.extend([[members[i],members[j]] for i,j in zip(aa,bb)])
        details.update(metacell_members=members,metacell_pairs=np.c_[aa,bb].tolist(),metacell_quotas=qq,metacell_transform=md)
        eligible={c:w for c,w in pools.items() if len(w)>=sum(map(len,pools.values()))/10}
        if len(eligible)>=3:
            tm,tc,tmem=metacells(x,eligible,rng,number=1,cap=100)
            tri=list(itertools.combinations(range(len(tc)),3))
            tt=(tm[[v[0] for v in tri]]+tm[[v[1] for v in tri]]+tm[[v[2] for v in tri]])*.5
            tt=tt.tocsr();tt.data=np.rint(tt.data);tt.eliminate_zeros();blocks.append(tt)
            kinds.extend(['triplet']*len(tri));origins.extend([[int(tc[i]) for i in v] for v in tri])
            parents.extend([[tmem[i] for i in v] for v in tri]);details.update(triplet_members=tmem)
    result=sparse.vstack(blocks,format='csr')
    return result,dict(kind=kinds,parents=parents,origins=origins,requested=int(n),actual=result.shape[0],details=details)


def thinning_simulate(x,n,rng):
    if not np.isfinite(x.data).all() or (x.data<0).any() or (x.data!=np.floor(x.data)).any():
        raise ValueError('binomial thinning requires nonnegative integer UMI')
    totals=np.asarray(x.sum(axis=1)).ravel()
    pool=np.flatnonzero((totals>0)&(totals>=np.quantile(totals,.05))&(totals<=np.quantile(totals,.95)))
    if len(pool)<2:pool=np.flatnonzero(totals>0)
    if len(pool)<2:raise ValueError('fewer than two positive parents')
    a=rng.choice(pool,n);b=np.array([rng.choice(pool[pool!=i]) for i in a])
    subset=rng.choice(n,n//2,replace=False)
    pa=np.ones(n);pb=np.ones(n);pa[subset]=rng.uniform(.2,.8,len(subset));pb[subset]=1-pa[subset]
    xa=x[a].astype(np.int64).tocsr();xb=x[b].astype(np.int64).tocsr()
    ka=xa.copy();kb=xb.copy()
    for kept,prob in [(ka,pa),(kb,pb)]:
        kept.data=rng.binomial(kept.data,np.repeat(prob,np.diff(kept.indptr)))
    da=xa-ka;db=xb-kb
    # Conservation checked gene-wise without materializing dense cell x gene arrays.
    assert (ka+da!=xa).nnz==0 and (kb+db!=xb).nnz==0
    out=(ka+kb).tocsr();out.eliminate_zeros()
    denom=pa*totals[a]+pb*totals[b]
    effective=np.divide(pa*totals[a],denom,out=np.full(n,.5),where=denom>0)
    return out,dict(kind=['thinned' if i in set(subset.tolist()) else 'sum' for i in range(n)],
        parents=np.c_[a,b].tolist(),origins=[None]*n,requested=n,actual=n,
        thinning_indices=subset.tolist(),raw_retention_a=pa.tolist(),raw_retention_b=pb.tolist(),
        expected_normalized_a=effective.tolist(),retained_a=np.asarray(ka.sum(axis=1)).ravel().tolist(),
        retained_b=np.asarray(kb.sum(axis=1)).ravel().tolist(),discarded_a=np.asarray(da.sum(axis=1)).ravel().tolist(),
        discarded_b=np.asarray(db.sum(axis=1)).ravel().tolist(),
        conservation_verified=True,counts_data_sha256=array_hash(out.data))


def residual_qc(totals,detected,above,nreal):
    t=np.log1p(totals)
    center=float(t[:nreal].mean());scale=max(float(t[:nreal].std()),1e-8)
    u=(t-center)/scale
    design=np.c_[np.ones(len(u)),u,u*u]
    fit=design[:nreal];ridge=np.diag([0.,1e-3,1e-3])
    outputs=[];params=[]
    for q in [detected,above]:
        response=np.log1p(q)
        coef=np.linalg.solve(fit.T@fit+ridge,fit.T@response[:nreal])
        residual=response-design@coef
        sd=max(float(residual[:nreal].std()),1e-3)
        outputs.append(np.clip(residual/sd,-10,10))
        params.append(dict(coefficients=coef.tolist(),residual_sd=sd))
    return np.column_stack(outputs),dict(depth_center=center,depth_scale=scale,fits=params,fit_n=nreal)


def origin_exclusions(scores,nreal,clusters,sim):
    remove=np.zeros(len(scores)-nreal,dtype=bool);groups={}
    for i,(kind,origin) in enumerate(zip(sim['kind'],sim['origins'])):
        if origin is not None and len(origin)==2 and kind!='triplet':
            groups.setdefault(tuple(origin),[]).append(i)
    diagnostics={};global_med=float(np.median(scores[:nreal]))
    for origin,idx in groups.items():
        if len(idx)<5:continue
        q10,med=np.quantile(scores[nreal+np.array(idx)],[.1,.5])
        refs=[np.quantile(scores[:nreal][clusters==c],[.5,.9]) for c in origin]
        rejected=any(q10<q[1] for q in refs) or med-max([global_med]+[q[0] for q in refs])<.1
        if rejected:remove[idx]=True
        diagnostics['+'.join(map(str,origin))]=dict(n=len(idx),q10=float(q10),median=float(med),rejected=bool(rejected))
    return remove,diagnostics


def ensemble_seeds(seed):
    return [int(seed)]+[int(np.random.SeedSequence([seed,0x534354,i]).generate_state(1)[0])%(2**31-1) for i in [1,2]]


def aggregate_members(scores, thresholds):
    scores=np.asarray(scores,dtype=float);thresholds=np.asarray(thresholds,dtype=float)
    if scores.ndim!=2 or thresholds.shape!=(scores.shape[0],) or not np.isfinite(scores).all() or not np.isfinite(thresholds).all():
        raise ValueError('invalid ensemble member scores/thresholds')
    return scores.mean(axis=0),float(thresholds.mean())
