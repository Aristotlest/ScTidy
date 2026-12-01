# ScTidy

ScTidy contains tidy-style facades and analysis helpers for AnnData workflows.
Modules live in the `sctidy` package and are imported explicitly, e.g.
`from sctidy.sc_qc import calculate_qc`. The wheel is a pre-release (0.1.0).

## Installation

```bash
# from a source checkout (builds the bundled Annoy C++ extension; needs a C++14 compiler)
pip install .                 # core dependencies only
pip install ".[scanpy,plotting]"   # add feature extras as needed; ".[all]" for all
# development: run tests from the checkout after building the extension in place
python setup.py build_ext --inplace
pip install ".[test]"
python -B -m pytest -q tests/
ruff check sctidy tests scripts examples   # static checks used by CI (ruff==0.17.6; rules in pyproject.toml)
```

R is not required at runtime; R oracle tests are skipped when `Rscript` is not
available or `SCTIDY_SKIP_R_ORACLES=1` is set. A few slow or extra-library R
oracles are opt-in; `SCTIDY_RUN_R_ORACLES=1` enables all of them (see
`tests/r_oracle_switch.py` and `docs/DEPENDENCIES.md`). Tests that download live KEGG
data (KEGG is not redistributed in this repository) run only with
`SCTIDY_RUN_NETWORK_TESTS=1`. Gene annotation SQLite databases
are not distributed; see `docs/GENE_ANNOTATION_DB.md` (search order: explicit
path, `SCTIDY_ANNOTATION_DIR`, `$XDG_CACHE_HOME/sctidy/annotations`, then the
checkout's `annotations/`).

R/Seurat users can work with cell metadata through dplyr-style verbs on
`ScTidyObject` (`filter`, `select`, `mutate`, `subset`, `fetch`, `count`,
`group_by`/`summarise`, also as `>>>` pipeline functions in `sctidy.verbs`);
see the [R → ScTidy cheat sheet](docs/TIDY_VERBS.md).

Every public function and class, with the purpose of each parameter and its
return value, is listed in the [function reference](docs/FUNCTIONS.md).

Capabilities have different optional dependencies. See `docs/DEPENDENCIES.md`
and the files in `requirements/`; they are capability lists, not a complete
resolver lock. Reference implementations, versions and tolerances used by the
tests are listed in [docs/VALIDATION.md](docs/VALIDATION.md). Some modules require external programs or user-supplied resources.

License and redistribution status is mixed and requires review before conveying
a combined distribution. In particular, see `licenses/scdblfinder/NOTICE.md`,
`licenses/scdblfinder/COPYING`, `NOTICE.md`, and the license files under `sctidy/_vendor/`. This
project does not make a blanket claim that every module can be redistributed
under one permissive license.

Raw unfiltered droplets can be tested with the [native multinomial
emptyDrops-based subset](docs/DROPLET_CELL_CALLING.md), with explicit capture
libraries, separate selection, and disclosed Good-Turing/retention limitations.

The [native CellChat communication core](docs/CELLCHAT.md) accepts caller-curated
flattened resources; see its runnable synthetic example, GPL source attribution,
and cell-label inference boundaries.

The [native ambient RNA subtraction module](docs/AMBIENT_RNA.md) provides
capture-separated SoupX-style capped subtraction with explicit rho, curated
known negatives or an automatic marker-based estimate, and sparse output; it is a
clean-room reimplementation (see `docs/cleanroom/soupx/`).

## Scoped replacement of selected R computations

Two-signature UCell scoring and descriptive cell/sample correlations are
available through `calculate_gene_score_correlation`; existing score tables use
`correlate_gene_scores`. Plotnine plotting is separate. See the
[usage, runnable example and statistical boundaries](docs/GENE_SCORE_CORRELATION.md).

Regulon analysis also supports [descriptive four-condition AUC responses and
sample-grouped elastic-net selection](docs/REGULON_RESPONSE_AND_ENET.md), without
altering the HC+pseudotime evidence tiers.

Monocle2-compatible trajectory migration is tracked in
[the Python trajectory-core contract](docs/MONOCLE2_PYTHON_CORE.md). The first
native core is business-equivalent and explicitly does not claim bitwise DDRTree
reproduction.

ScTidy provides a bounded native Python GAM subset: a Gaussian single-smooth
cubic-shrinkage model with optional precision weights. The validated public
range is k=3..30. The pseudotime trend plot uses this Gaussian GAM.
Runtime fitting uses internal NumPy/SciPy implementations; it does not use
mssm, call R or load fitted reference results.

See [GAM scope and limits](docs/VALIDATION.md#gam-scope) and the
[GAM replacement notes](docs/ALGORITHMIC_REPLACEMENT_GAM.md).
The earlier Poisson and joint-smooth research fitters are not part of the
package. This is bounded business-scope validation, not full `mgcv` replacement,
arbitrary-GAM support, release-wide acceptance or real-data validation.
