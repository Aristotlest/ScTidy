# ctxcore-derived regulon, recovery and Feather ranking database code

`sctidy/_ctxcore_native.py` (used by `sctidy/_pyscenic_native.py` and the regulon
wrappers) is a native port of the ctxcore pieces listed below.

- Upstream: ctxcore 0.2.0 (PyPI wheel installed in the sctidy environment),
  https://github.com/aertslab/ctxcore. Authors: Bram Van de Sande, Gert Hulselmans.
- Upstream licence: GNU General Public License v3 (wheel metadata). The licence text
  shipped with the wheel is reproduced verbatim in `COPYING`
  (`ctxcore-0.2.0.dist-info/LICENSE.txt`, SHA-256
  `480cf3b68c7be050bd59d28f5f7b67cd6c837001411dd087a4858273d167c7c6`). No "or later"
  grant was found, so the derived module is treated as GPL-3.0-only inside the
  GPL-3.0-or-later scTidy distribution.

Ported (SHA-256 of the installed upstream files):

| Upstream file | SHA-256 | Ported parts |
| --- | --- | --- |
| `ctxcore/genesig.py` | `dc6ec5628c17d8aab05081d29a7cd58452c2840b0b274e30b51413527464bd68` | `GeneSignature`/`Regulon` (genes, weights, add, union, noweights, copy) |
| `ctxcore/recovery.py` | `5e66a93969abd355e23e560f7f24eecbd65a0069f22724867efe660606f37fca` | `derive_rank_cutoff`, `rcc2d`, `recovery`, `weighted_auc1d`, `auc2d`, `aucs`, `leading_edge` |
| `ctxcore/rnkdb.py` | `005e36714965879f6bfa9f1c9be8a6215ac4098b89debb366bd0931ae3244948` | `FeatherRankingDatabase` |
| `ctxcore/ctdb.py` | `7b8cad297da059fbf72eecd127bbc58a7273e6e16c0f222a9a1b19fc2d53bd70` | Feather v1/v2 detection, filename typing, index-column discovery, subset loading |
| `ctxcore/datatypes.py` | `8a3f3ea3906b115f955ab99c84e4e87a5761e58d804896498dd1874826ca8e22` | `RegionOrGeneIDs` ordering |

Modifications: plain Python classes replace attrs/frozendict/cytoolz/yaml with the same
ordering and merge semantics; only the pyarrow engine is retained; polars, scores
databases, GMT/YAML I/O and caching are not ported. Numba kernels are kept verbatim except that
`weighted_auc1d` sums with `sctidy._numba_sum.sequential_sum` instead of `np.sum` (same value
as a clean `np.sum`, independent of fastmath code compiled earlier in the process).
Oracle: `tests/regulon/test_regulon_native_oracle.py`.

This notice is not a legal opinion.
