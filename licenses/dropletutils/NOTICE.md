# emptyDrops-based multinomial implementation

`qc/cell_calling.py` is an algorithmic Python adaptation of DropletUtils
emptyDrops/testEmptyDrops/ambientProfileEmpty and edgeR Simple Good-Turing.
The adapted module is distributed under GPL-3.0-or-later; see COPYING.
Other scTidy modules retain their existing licensing.

Reference sources (Bioconductor 3.20 release, the legacy R baseline; the same
versions are installed in the reference R environment):

- DropletUtils 1.26.0, https://bioconductor.org/packages/3.20/bioc/src/contrib/DropletUtils_1.26.0.tar.gz,
  GPL-3. Authors include Aaron Lun, Jonathan Griffiths, Davis McCarthy,
  Dongze He, Rob Patro. testEmptyDrops/emptyDrops are in R/emptyDrops.R,
  ambientProfileEmpty and .safe_good_turing in R/ambientProfileEmpty.R, the
  Monte Carlo counter in src/montecarlo_pval.cpp.
- edgeR 4.4.2, https://bioconductor.org/packages/3.20/bioc/src/contrib/edgeR_4.4.2.tar.gz,
  GPL (>=2). R goodTuringProportions by Gordon Smyth; Simple Good-Turing core
  (src/good_turing.c) credited to Aaron Lun, Gordon Smyth, Lizhong Chen, based on
  Geoffrey Sampson's algorithm. See SOURCE-HASHES.json for tarball and file
  SHA-256 digests.

History: the port was first written against development snapshots
(DropletUtils 1.33.2, commit ba4152de3596abef3bd69f9ce441aec8ea4c912e; edgeR
4.99.12, commit c483b95042073b88571d5b084dbab39951d04611), recorded under
`previous_inspection` in SOURCE-HASHES.json. Between those snapshots and the
release, the followed code (testEmptyDrops internals, ambientProfileEmpty,
.compute_ambient_stats, .safe_good_turing, .compute_multinom_prob_*,
.permute_counter, montecarlo_pval, BH/retain logic in emptyDrops,
goodTuring/goodTuringProportions, good_turing.c) is identical apart from
whitespace and documentation, except one default: release testEmptyDrops has
`alpha=NULL` (Dirichlet-multinomial with alpha estimated from the ambient
droplets), the snapshot had `alpha=Inf` (multinomial). This module corresponds to
an explicit `alpha=Inf`; with that argument its likelihood and test follow the
release code.

barcodeRanks was inspected but is not implemented. No upstream code is imported
at runtime. This is NOT a complete DropletUtils port. Changes include multinomial
only (upstream `alpha=Inf`; the release default estimates alpha), no knee, string
capture labels, no count rounding, bounded NumPy simulation, and explicit failure
for under-supported Good-Turing spectra. Unlike upstream .safe_good_turing, this
module never replaces zero estimated mass by 1/N. When all active genes are
ambient-observed, positive Good-Turing probabilities are explicitly renormalized
(conditioning on observed finite support).

The likelihood, +1 correction, zero-hit Limited flag, ambient exclusion from BH,
and high-total retention (Total >= retain, following source rather than the
prose's strict 'above') follow the upstream algorithmic contract.
NumPy draws/RNG and conservative floating tie handling are not bitwise R parity.
`tests/qc/test_sc_cell_calling_r_oracle.py` compares against DropletUtils 1.26.0 /
edgeR 4.4.2 on synthetic counts (deterministic quantities rtol 1e-12; Monte Carlo
p-values within a predeclared binomial bound).
