# Graph trajectory functions

`sc_trajectory.run_paga` and `run_dpt` are independent Scanpy alternatives requiring an explicit existing neighbors graph. They do not normalize data, build neighbors, select features, plot, or infer a Monocle-style principal graph.

```python
from sctidy.trajectory.paga import run_paga, run_dpt

paga = run_paga(adata, groupby='celltype', neighbors_key='neighbors')
ordered = run_dpt(paga, root_cell='barcode-001', neighbors_key='neighbors')
```

PAGA stores native undirected partition connectivity under `uns['trajectory_paga']`. DPT stores diffusion coordinates, graph component labels, and root-relative pseudotime in `obsm`/`obs`; cells outside the root's connected component have missing pseudotime. The root is an explicit barcode. Both functions return a detached object by default; `inplace=True` commits only after successful computation and validation. `sctidy_object` provides `run_paga` and `run_dpt` forwards.

These are Python alternatives for topology and pseudotime; Monocle-specific ordering/State/branch tests are not implemented. PAGA is not directional cell fate, and DPT is not evidence of transcriptomic time or causality. Existing celltype/State metadata is left untouched. See [TRAJECTORY_INPUT.md](TRAJECTORY_INPUT.md) for upstream count filtering and sampling, which are separate operations.
