# Changelog

## 0.5.1

Fixes and safety changes; no public function or parameter was removed or renamed.

### Results that can change

- **Scrublet scores.** The bundled Annoy extension used by `run_scrublet` is no longer
  compiled with `-march=native`. The 0.5.0 Linux wheel contained AVX-512 instructions,
  so it could fail on CPUs without AVX-512, and Annoy's approximate neighbours depend on
  the instruction set (scalar, AVX and AVX-512 distance sums differ in the last bits).
  The 0.5.1 build uses the baseline instruction set of the architecture and gives the
  same neighbours on every CPU of that architecture. Scrublet scores and calls can
  therefore differ slightly from 0.5.0 on the same input. The build variant and compiler
  flags are recorded in `uns['sctidy']['scrublet']['annoy_build']`;
  `SCTIDY_ANNOY_NATIVE=1` restores `-march=native` for a local source build. The
  upstream oracle tests now run upstream Scrublet on the same bundled Annoy build and
  require identical results. See `docs/SCRUBLET.md`.

### Fixes

- `sctidy_object(adata)` of an AnnData the caller still holds no longer shares that
  AnnData's matrices read-only with later results: the first non-inplace step copies
  them, so a later in-place edit through `adata` cannot reach a result. Passing a
  temporary (`sctidy_object(sc.read_h5ad(path))`) and chaining scTidy results share
  unchanged matrices as before.
- `obj.meta`, `obj.metadata` and `obj.features` edited from user code are recorded as an
  `untracked_modification` history step, like `obj.obs` and `obj.var`.
- `obj.native(f, inplace=True)` with a function that returns a view stores an actual
  AnnData (the view is copied). The docs state that a function returning a new AnnData
  leaves earlier `obj.adata` handles on the old data.
- `sctidy_dict` inplace methods (`run_seurat_umap`, `rerun_umap`) compute every sample
  first and only then write the results back, so a sample that fails leaves all samples
  unchanged.
- Monocle 2 extensions (`run_monocle2_beam_all_branch_points`,
  `assess_monocle2_trajectory_stability`, `diagnose_monocle2_trajectory`,
  `run_monocle2_sample_pseudotime_test`) run in the single-thread scope like the rest of
  the release; `n_jobs` accepts only 1 (0.5.0 accepted up to the CPU count and started
  joblib processes).
- Monocle 2 ID validation rejects whitespace-only gene and cell IDs.
- `sctidy.sc_spatial_plotting` imports without matplotlib (`prepare_spatial` does not
  need it).

### Performance

- 118 module-level numba kernels (fGSEA, SingleR, knncolle KMKNN, Seurat Louvain, R
  k-means, glmnet IRLS, scran markers, CellPhoneDB, edgeR) are compiled with
  `cache=True`, so a new process loads them from numba's cache instead of recompiling
  (e.g. the edgeR dispersion tests: 10.3 s cold, 0.8 s with the cache). DESeq2 and
  glmGamPoi-style kernels bind C functions through ctypes, which numba cannot cache;
  they are still compiled once per process. See `docs/DESIGN.md` "Numba kernels".
- Large NumPy arrays in nested `uns` dicts (at least 1 MiB, e.g. spatial images) are
  shared read-only between a result and its input instead of deep-copied on every
  non-inplace step; `obj.adata` makes them writable (copying when another object still
  holds them).

### Tests and docs

- New checks: object/dict methods take the same parameters and defaults as the
  functions they forward to (documented exceptions listed in the test); every public
  function with an `n_jobs` parameter is single-threaded; the release wheel's Annoy
  build is `portable` (`scripts/check_wheel.py`).
- README: the validation claim now points to `docs/VALIDATION.md`, which lists each
  comparison and its tolerance.
- Example notebooks and scripts follow the 0.5.0 API. Ten notebooks and two scripts
  under `examples/` and `notebooks/` still used the pre-0.5.0 `method=`/`flavor=`
  arguments (now `route=`), the removed `run_subcluster_workflow` (now
  `find_subclusters` / `rerun_subclustering`) or spatial gene IDs where the readers
  now name features by gene symbol, and stopped with an error. Notebooks whose text
  describes Louvain clustering pass `cluster_method='louvain'`, since the default
  `sctidy` workflow clusters with Leiden. Every notebook that runs from bundled
  synthetic data was re-executed with 0.5.1 and saved with its outputs (the FASTQ and
  CellPhoneDB validation notebooks need local inputs and keep their saved outputs).
  A new test checks every scTidy call in every notebook against the current signatures.
