# Modified alignment and reducedMNN integration (2026-11-13)

Source: Bio-Babel/Monocle3-python, commit
11897dba008b4c1e00710b1b8178162a233ce138, Jeffery Liu (declared author).
`monocle3/alignment.py` and `_batchelor.py` are the direct Python inputs.
Original Artistic-2.0 declaration, original LICENSE pointer, full Artistic text
and underlying Monocle3 MIT copyright/disclaimer are retained in this directory.
Distinct modified names: `trajectory/monocle3_alignment.py` and `trajectory/_monocle3_mnn.py`.
Original package is neither installed, imported nor replaced by these modules.
Source SHA256 inventory and modification hashes: ALIGNMENT-SOURCES.json.

## Additional underlying source and terms

The upstream Python `_batchelor.py` explicitly ports batchelor R reducedMNN /
fastMNN helpers and BiocNeighbors mutual-neighbor logic. Actual installed
reference: batchelor 1.22.0 (GPL-3; Aaron Lun, author/maintainer; Laleh Haghverdi,
contributor); BiocNeighbors 2.0.1 (GPL-3; Aaron Lun, author/maintainer/copyright
holder). No years or extra copyright claims are invented. Their complete
original DESCRIPTION metadata is retained as BATCHELOR-DESCRIPTION and
BIOCNEIGHBORS-DESCRIPTION. GPL-3.txt is the unmodified full R-distributed GPL-3.
The reducedMNN modified core `trajectory/_monocle3_mnn.py`, including its R-reference
adaptations, is supplied under GPL-3, preserving the Python source's Artistic
notices as well. This is not a claim that upstream Python's single Artistic
label removes the underlying GPL requirements. Combined distribution must
respect GPL requirements; scTidy's umbrella notice is not a replacement or a
legal clearance of the combined distribution. The local wheel contains Python
source, not only bytecode. No external publication is performed here.

Official algorithm: Haghverdi L, Lun ATL, Morgan MD, Marioni JC (2018),
'Batch effects in single-cell RNA-sequencing data are corrected by matching
mutual nearest neighbors.' Nature Biotechnology 36:421–427,
doi:10.1038/nbt.4091. Retain this citation in scientific use.

## Modifications / scope

- Explicit cell-by-dimension embedding and new output/result keys; native
  AnnData / sctidy_object; copy default and atomic validation before writing.
- Safe one-sided Patsy formula reuses existing scTidy validator. No textual
  renaming of dotted columns (use Q("name.with.dots")); no column collision.
  Unused categories dropped. Reject no-intercept, NA, nonfinite, rank-deficient
  and zero-residual-df designs. Retain intercept, subtract non-intercept OLS.
  No claim of R contrasts for arbitrary formula language or aliased designs.
- Native exact cKDTree search; ties resolve by row ID, not Kmknn's unspecified
  tie order. Rowwise tie expansion, sparse MNN intersection, O(n*k) neighbor
  storage; no dense cell-square matrix. Global RNG is never reset or consumed.
- Sequential merge order, mutual pairs, per-anchor average corrections, batch
  direction variance removal on both sides, previous-direction orthogonalizing
  of later batches, tricube local smoothing, R-style per-batch lost variance.
  No batch-mean alignment substitution, Harmony, cosine normalization or PCA.
- k caps match available reference/MNN anchor counts. Single batch is explicit
  no-op. Reject missing labels before conversion, mixed label types without
  explicit order, no pairs, undefined zero batch direction, zero kernel support.
  No silent fallback to uncorrected concatenation or uniform correction.
- Categorical order / explicit batch_order are honored; noncategorical labels
  sort by Python Unicode/numeric order, not arbitrary R locale collation.
- Caller subset only: no auto.merge, prop.k, restrict, custom tree, or skip rule.
  Returned merge diagnostics use original zero-based cell row indices and the
  documented native schema, not R's S4 merge.info container.

R runtime is offline validation only, not production dependency. R snapshots,
numerical comparisons and limitations are in the external validation directory.
THIS SOFTWARE IS PROVIDED WITHOUT WARRANTY under the respective license terms.
