"""Oracle for run_scanpy_label_transfer: unpatched scanpy.tl.ingest on pynndescent 0.5.

scanpy 1.11 ingest runs on pynndescent < 0.7 without changes. Install pynndescent 0.5.13 into a
separate directory and pass it first on the path, then write oracle.npz next to this file:

    pip install --no-deps --target /tmp/pynn05 pynndescent==0.5.13
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B make_fixture.py /tmp/pynn05

The inputs are stored so that the test rebuilds the same reference with scanpy. The query
neighbours of ingest's approximate search (pynndescent) are stored as well: pynndescent 0.7 can
return other neighbours for a few cells, so the test compares labels where the neighbours agree.
"""
import sys
from pathlib import Path

if __name__ == '__main__':
    sys.path.insert(0, sys.argv[1])
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pynndescent  # noqa: E402
import scanpy as sc  # noqa: E402
from scanpy.tools._ingest import Ingest  # noqa: E402


def data():
    rng = np.random.default_rng(5)
    labels = rng.choice(list('abcd'), 360)
    codes = pd.Categorical(labels).codes
    rate = rng.gamma(2, 1, size=(1, 60)) * rng.choice([0.5, 1, 2], size=(360, 1))
    x = np.log1p(rng.poisson(rate, size=(360, 60))).astype(np.float32)
    x[:, :20] += (codes[:, None] == np.arange(20)[None, :] % 4) * 1.5
    query = (x[:120] + rng.normal(scale=0.3, size=(120, 60))).astype(np.float32)
    return x[120:], labels[120:], query


def reference(x, labels):
    ref = ad.AnnData(x, obs=pd.DataFrame({'t': pd.Categorical(labels)},
                                         index=[f'r{i}' for i in range(len(x))]),
                     var=pd.DataFrame(index=[f'g{i}' for i in range(x.shape[1])]))
    sc.pp.pca(ref, n_comps=15, random_state=0)
    sc.pp.neighbors(ref, n_neighbors=15, n_pcs=15, random_state=0)
    sc.tl.umap(ref, random_state=0)
    return ref


if __name__ == '__main__':
    assert pynndescent.__version__.startswith('0.5'), pynndescent.__version__
    x, labels, xq = data()
    ref = reference(x, labels)
    query = ad.AnnData(xq, obs=pd.DataFrame(index=[f'q{i}' for i in range(len(xq))]),
                       var=pd.DataFrame(index=ref.var_names))
    out = {}
    for k in (None, 5):
        kwargs = {} if k is None else {'k': k}
        mapped = sc.tl.ingest(query, ref, obs='t', inplace=False, random_state=0, **kwargs)
        tag = 'default' if k is None else f'k{k}'
        out[f'labels_{tag}'] = np.asarray(mapped.obs['t'], dtype=str)
        out[f'pca_{tag}'] = mapped.obsm['X_pca']
        out[f'umap_{tag}'] = mapped.obsm['X_umap']
        search = Ingest(ref)
        search.fit(query)
        search.neighbors(k=k)
        out[f'neighbors_{tag}'] = search._indices
    np.savez_compressed(Path(__file__).with_name('oracle.npz'), reference_x=x, reference_labels=labels,
                        query_x=xq, reference_umap=ref.obsm['X_umap'],
                        versions=np.array([f'scanpy {sc.__version__}', f'pynndescent {pynndescent.__version__}',
                                           f'anndata {ad.__version__}']), **out)
    print({key: value.shape for key, value in out.items()})
