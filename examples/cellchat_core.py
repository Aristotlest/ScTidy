"""Runnable synthetic fixture; no curated biology and no automatic saves."""
import importlib.util
import sys
from pathlib import Path

# Prefer an installed module; add the checkout only when it is not importable.
if importlib.util.find_spec("sctidy") is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sctidy.communication.cellchat import infer_cellchat_communication

x = np.array([[2, 0, 1], [2, 0, 1], [0, 3, 1], [0, 3, 1]], float)
a = ad.AnnData(
    sparse.csr_matrix(x),
    obs=pd.DataFrame({"group": ["sender"] * 2 + ["receiver"] * 2},
                     index=["c1", "c2", "c3", "c4"]),
    var=pd.DataFrame(index=["L", "R", "C"]),
)
a.uns["sctidy"] = {"sources": {"X": {"kind": "normalized"}}}
resource = pd.DataFrame({
    "interaction_id": ["synthetic-1"], "ligand": ["L"], "receptor": ["R"],
    "pathway_name": ["synthetic-pathway"], "receptor_subunits": ["R|C"],
    "co_A_receptor": ["C"],
})
resource_before = resource.copy(deep=True)
result = infer_cellchat_communication(a, source="X", groupby="group", species="human",
                      resource=resource, n_boot=20, random_seed=7)
assert isinstance(result, dict)
assert set(result) == {"interactions", "pathways", "network", "group_sizes", "provenance"}
assert len(result["interactions"]) == 4
assert len(result["pathways"]) == 4
assert len(result["network"]) == 4
np.testing.assert_array_equal(a.X.toarray(), x)
pd.testing.assert_frame_equal(resource, resource_before)
print(result["network"].to_string(index=False))
