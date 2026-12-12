# FASTQ -> counts + velocity input (Cell Ranger / STARsolo)

## Recommended: one run, native AnnData into downstream analysis

The unified entry point reuses the existing backends and readers and adds no new workflow or data container. `backend` must be given explicitly and has no default: `'cellranger'` (Cell Ranger count, expression counts only, no velocity layers), `'starsolo'` (STARsolo `--soloFeatures Gene Velocyto`, counts plus spliced/unspliced/ambiguous) or `'both'`. A missing or unknown value raises a `ValueError` that lists the three options; `'velocyto'` raises a `ValueError` explaining that running velocyto was removed and STARsolo should be used instead (existing loom files are read with `velocity_loom.add_velocity_layers_from_loom`). `run=False` (the default) returns a plan. `run=True` with a single backend returns one `sctidy_object`; `adata = result.adata` goes straight into the current QC, clustering, marker and plotnine steps. `backend='both'` returns `{'cellranger': obj, 'starsolo': obj}`; each `.adata` is independent and the backend counts are not merged. You do not need to locate the MTX by hand, and you do not need to call a reader again to load a large matrix just to save it.

Within this workflow, spliced/unspliced counts for RNA velocity come only from the STARsolo Velocyto matrix (`Solo.out/Velocyto/filtered|raw`); scTidy no longer runs velocyto, and Cell Ranger only provides expression counts. Loom files made by velocyto outside scTidy are read with `velocity_loom.add_velocity_layers_from_loom` (see [VELOCITY_ANALYSIS.md](VELOCITY_ANALYSIS.md)).

```python
from pathlib import Path
from sctidy.fastq.omics_workflow import fastq_to_object

# Explicit execution: inspect a dry-run plan with the same arguments first.
result = fastq_to_object(
    'S1', '/data/S1_fastqs', None, '/results/unique_run',
    backend='starsolo',
    starsolo_genome_dir='/refs/STAR-2.7.11b-index',
    starsolo_whitelist='/refs/3M-february-2018.txt',
    starsolo_chemistry='10x_3prime_v3',  # Confirm from experiment metadata.
    run=True,
)
adata = result.adata
bam_path = Path(adata.uns['sctidy']['fastq_workflow']['bam'])
assert bam_path.is_file()  # Native BAM is retained, not converted into H5AD.
# Optional, explicit save of the already loaded AnnData; no matrix re-read.
destination = Path('/results/S1.h5ad')
if destination.exists():
    raise FileExistsError(destination)
adata.write_h5ad(destination)
```

By default a run does not save H5AD. You can also pass `output_h5ad` explicitly to the unified entry point; its existing no-overwrite rule is unchanged. Native `adata.write_h5ad` itself can overwrite, so the example checks the path first; this is not an atomic no-overwrite guarantee under concurrency, so use a new, exclusive output directory. BAM/BAI and vendor native files are not deleted because you use AnnData/H5AD. The BAM path is stored in `uns['sctidy']['fastq_workflow']['bam']`, and the BAI path created during STARsolo validation is also registered as `bai`.

`X` / `layers['counts']` hold raw expression counts. For the STARsolo backend the three layers `spliced`, `unspliced` and `ambiguous` are required and aligned on the same two axes. The Cell Ranger backend has only `counts`, and `uns['sctidy']['fastq_workflow']['velocity_layers']` is `False`. Expression counts are not required to equal the sum of the splice layers. QC uses `source='layer:counts'` explicitly; normalization writes a separate `lognorm` layer, does not overwrite counts and does not guess the species. Downstream transforms keep the default non-mutating semantics; `.adata` itself is a writable native reference, with no extra immutability guarantee.

Runnable example: [`notebooks/fastq_tiny_validation.ipynb`](../notebooks/fastq_tiny_validation.ipynb). It uses the bundled tiny software-test FASTQ, an explicit chemistry and a compatible reference. One unified call reads the result automatically, followed by counts QC, filtering, lognorm, HVG/PCA, neighbors/UMAP/Leiden, markers and actual plotnine plotting. The explicit save writes the existing AnnData directly and checks the values after reading back. Input hashes, a unique output directory, cleanup of temporary symlinks and per-stage measurements are kept. The saved outputs come from one local run on both lanes of the bundled tiny FASTQ with STAR 2.7.11b (1107 cells, 273 genes); paths in the outputs are shown as the environment variables that set them (`SCTIDY_TINY_FASTQ_DIR`, `SCTIDY_STAR_TINY_INDEX`, `SCTIDY_10X_WHITELIST`, `SCTIDY_STAR`, `SCTIDY_SAMTOOLS`, `SCTIDY_OUTPUT_BASE`). External computation, the BAM check and matrix reading in the unified call are counted together as `fastq_to_object_with_children_and_read`; internal stage times or memory are not made up. This tiny STAR software run does not represent real research data or acceptance of the Cell Ranger/Space Ranger vendor pipelines; synthetic contract tests of the different backends also do not represent real vendor runs. The notes below apply only to their original scope.

Real vendor runs (2026-11-28, public data): Cell Ranger 10.0.0, through `fastq_to_object(backend='cellranger', chemistry='SC3Pv3', run=True)`, processed the public 10x PBMC 1k v3 FASTQ (GRCh38-2024-A) and gave 1,221 cells × 38,606 genes; the AnnData read in matched, value by value, an independent `scanpy.read_10x_h5` read of the same output. This is a vendor-tool run validated on public data, not research-data acceptance. The same FASTQ was run for real with `backend='starsolo'` (STAR 2.7.11b, samtools 1.21, an index built in-house from the same GRCh38-2024-A reference, `starsolo_chemistry='10x_3prime_v3'`): 1,229 cells × 38,606 genes; the four layers counts/spliced/unspliced/ambiguous matched a direct read of the Solo.out MTX value by value, and BAM/BAI passed samtools checks. It shares 1,216 cells with Cell Ranger (Jaccard 0.985), and the Spearman correlation of per-cell total UMI is 0.984. The two backends use different native barcode conventions (Cell Ranger `AAAC…-1`, STARsolo without suffix); when reading STARsolo, scTidy adds `-1` to the obs names and `original_barcode` keeps each tool's original value, so obs names of the two backends can be aligned directly. SAW 8.3.0 `saw count` was run for real once outside scTidy with the same parameters (Stereo-seq public mouse brain chip SS200000135TL_D1, `--skip-cellbin --no-bam`); scTidy read its `tissue.gef` and the GEM exported by geftools and got exactly the same AnnData at bin 1 and bin 50 (details in [SPATIAL_WORKFLOW.md](SPATIAL_WORKFLOW.md#stereo-seq-boundary-saw-83-saw-count)). `execute_stereoseq_workflow(run=True)` itself is covered only by tests with a synthetic `saw` stand-in.

`fastq/omics_workflow.py` provides single-sample 10x Gene Expression orchestration: Cell Ranger `count` produces the filtered matrix and a kept BAM, which are read into a native AnnData with expression counts only. The STARsolo backend in `fastq/starsolo_workflow.py` produces both Gene counts and Velocyto spliced/unspliced/ambiguous matrices. The output is counts / velocity input data, not a velocity model; no QC, normalization, integration/batch correction, moments or velocity model is run. Saving h5ad requires an explicit `output_h5ad`.

The old workflow refers to an internal Snakemake workflow (`sc_workflow.smk`, `rename_fastq4cellranger.py` and `sc_workflow.yaml`). The old scripts targeted SRR naming/single lane; the rename script renamed files directly, which risks the source files; and some local resource parameters are outdated. This implementation accepts only `sample_Sn_Lnnn_R1/2_nnn.fastq[.gz]` pairs and does not rename or concatenate multiple samples.

Several samples: `find_fastq_paths('fastq', platform='10x_chromium')` reads these names (in the folder and its direct subfolders) into a `sctidy_dict` `{sample_id: fastq_dir}`, the sample being the FASTQ prefix; `run_omics_workflow_batch(fastqs, platform='10x_chromium', output_dir=..., transcriptome=..., run=True)` runs Cell Ranger count per sample one after another, and its `sample_paths` (`{sample_id: run_dir}`) go to `load_samples(runs['sample_paths'], platform='10x_chromium')`, so QC, SoupX (raw droplets from `load_samples(runs['sample_paths'], platform='10x_chromium', matrix='raw')`) and integration follow as for matrix input. Files are only found, never renamed or merged.

This route does not promise support for general non-10x, multimodal or multi-sample data; plate, snRNA, 5′ protocols, VDJ, ATAC or multiome need separate validation. `run=False` only builds a plan; it does not check that tools are executable and does not run any analysis. `run=True` really uses compute resources. Before starting, the Cell Ranger backend only requires `cellranger` to be available; the STARsolo backend requires STAR and samtools (gzip FASTQ also needs zcat). velocyto is no longer needed. Cell Ranger cannot be installed with pip; if `cellranger` is not on PATH, give the path to its executable explicitly.

### Removed velocyto run step and migration

scTidy no longer runs velocyto from FASTQ. Existing velocyto loom files made elsewhere are still read with `velocity_loom.add_velocity_layers_from_loom` (see the last row).

| Old interface | New approach |
| --- | --- |
| `fastq_to_object(..., backend='velocyto')` (old default) | `backend` must be explicit; for splice layers use `backend='starsolo'`, for expression counts only use `backend='cellranger'`. `'velocyto'` raises `ValueError`. |
| `fastq_to_object(..., gtf=, repeat_mask=, velocyto=, samtools_threads=, samtools_memory_mb=)` | Parameters removed (they only served velocyto); passing them raises `TypeError`. `samtools` is kept, only for STARsolo BAM checks/indexing. |
| velocyto `run10x` step of `plan_cellranger_workflow` / `execute_cellranger_workflow` | Only plans/runs Cell Ranger count; the velocyto parameters above are removed here too; the plan no longer contains `gtf`, `repeat_mask`, `loom_dir`, `velocity_enabled`. |
| `run_velocity_quantification(...)` | Removed; count from FASTQ with `fastq_to_object(..., backend='starsolo')` or `starsolo_workflow.run_starsolo`. |
| `merge_cellranger_velocity(...)`, `read_cellranger_velocity(...)` | Removed; for existing velocyto loom files use `velocity_loom.add_velocity_layers_from_loom(obj, {sample: loom})`; for existing STARsolo output use `starsolo_workflow.read_starsolo_velocity(run_dir, sample_id=...)`; to align existing counts and splice AnnData objects use `velocity_analysis.prepare_velocity_input`. |
| `fastq_to_h5ad(...)` (Cell Ranger + loom) | Kept as a thin wrapper of `fastq_to_object`: `backend` and `output_h5ad` must be explicit; `run=True` returns native AnnData (both returns a dict by backend). |

```python
from sctidy.fastq.omics_workflow import fastq_to_object
plan = fastq_to_object("S1", "/data/S1_fastqs", "/refs/cellranger", "/results/count",
                       backend="cellranger")  # default run=False: only builds a Cell Ranger count plan
# result = fastq_to_object(..., backend="cellranger", run=True)  # counts only, no velocity layers
# include_introns is a Cell Ranger parameter and is not equivalent to spliced + unspliced.
```

### Cell Ranger matching and output conventions

The plan selects only FASTQ files whose file-name prefix is exactly `sample_id`; other malformed FASTQ files are rejected, and other parseable samples are not mixed in. Lanes/chunks are paired by R1/R2. Index reads from bcl2fastq / `cellranger mkfastq` (`_I1_` / `_I2_`, same naming format) are tolerated: they are not paired and not passed to STARsolo; Cell Ranger / Space Ranger still handle them on their own through the `--fastqs` directory and `--sample` (2026-11-28, exposed by a public 10x FASTQ directory). The Cell Ranger backend reads filtered counts (if the H5 exists it is the only choice; if it is corrupt an error is raised with no fallback to MTX). Only Gene Expression features are kept (other feature types are dropped without a warning; `var['feature_type']` records the kept type). obs names are the barcodes with `obs['sample_id']`, as in `load_samples`, and var keeps the Cell Ranger feature annotations; `X` and `layer:counts` are recorded as Cell Ranger filtered gene-expression counts. Existing output is not overwritten by default; the target is created atomically from a temporary file through a hard link. An existing Cell Ranger run directory is rejected before the run.

Cell Ranger still always passes `--create-bam true`. Reason: BAM is no longer a velocity input, but for vendor backends that can produce BAM (Cell Ranger, Space Ranger, STARsolo) the project keeps BAM as a native output in all cases (see [FASTQ_RESOURCES.md](FASTQ_RESOURCES.md)) for external analyses such as QC, re-alignment and genotype demultiplexing; scTidy itself no longer reads the Cell Ranger BAM. Not producing BAM would be a cross-backend policy change and needs a separate decision.

### Vendor subprocess environment and log cleanup (2026-11-29)

Vendor programs wrapped by scTidy (Cell Ranger, Space Ranger, SAW 8.3, and STAR and samtools for STARsolo) no longer inherit the full process environment. At start only allowlisted variables are passed, with values unchanged: `PATH`, `HOME`, `USER`, `LOGNAME`, `SHELL`, `LANG`, `LANGUAGE`, `LC_*`, `TZ`, `TMPDIR`/`TMP`/`TEMP`, `LD_LIBRARY_PATH`, and the thread variables `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `NUMEXPR_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`, `BLIS_NUM_THREADS`; Cell Ranger / Space Ranger also get the Martian runtime settings `MRO_*`. Allowlisted names that still match a credential pattern (KEY, TOKEN, SECRET, PASSW, CREDENTIAL, COOKIE, AUTH, SESSION, PRIVATE, case-insensitive) are dropped too. Thread settings are unchanged: Cell Ranger and STARsolo still fix the 6 thread variables above to 1; Space Ranger and SAW only pass through thread variables the caller already has. The wrappers use only the local `--localcores/--localmem` mode and do not support cluster mode, so scheduler variables are not passed; `PYTHONPATH`, `LD_PRELOAD`, `MROFLAGS`, proxy variables, conda activation variables and similar are not passed. The `--version` / `count --help` probes use the same minimal environment. Basis: the 10x launchers set `PATH`/`PYTHONPATH`/`LANG`/`LC_CTYPE` and others themselves from their bundled `env.json` and unset `PYTHONPATH`, `LD_PRELOAD`, `MROPATH`; the SAW 8.3 launcher sets `PYTHONPATH`, `LD_LIBRARY_PATH`, `LIBRARY_PATH` itself; on this machine SAW 8.3.0, Space Ranger 4.1.0, Cell Ranger 10.0.0 and their bundled STAR/samtools all returned normally for `--version`/`count --help` in the minimal environment (2026-11-29, read-only probes; this does not represent a full counting run).

Cleanup after the run (runs on both success and failure, before output-validation errors):

- Cell Ranger / Space Ranger: Martian (v4.0.14 observed on this machine) writes part of the environment as `<timestamp> [environ] NAME=value` into the top-level `_log` of the pipeline directory, and the same `_log` is also packed in `<sample_id>.mri.tgz`. In both places each `[environ]` line keeps the timestamp, tag and NAME, and the value is replaced with `<redacted by scTidy>`; in `.mri.tgz` only the `_log` member is rewritten, and all other members are copied unchanged. A name-by-name check of real local runs found no environment dumps in other files such as `_jobinfo`, `_perf` and `_sitecheck`.
- STARsolo: STAR `Log.out` records only the command line and parameters, and samtools does not write the environment; only the start-up allowlist applies, with no log cleanup.
- In addition, if any other log line contains the full value (length >= 8) of a parent-process variable matching a credential pattern, that value is also replaced with the same placeholder (defense in depth; the value itself is not recorded or returned). Rewriting is atomic (temporary file in the same directory + replace), keeps file permissions and deletes no lines; symlinked logs are not rewritten.

Run record: the returned plan gains `log_redaction`, a per-file list of records. Each record has `path`, `exists`, `environ_lines`, `secret_value_lines`, `redacted_lines` (archives also have the rewritten `members`); only paths and counts are recorded, never values. The return values of `run_cellranger_workflow` / `execute_cellranger_workflow` carry this field; on failure the error message gives the number of cleaned lines.

## Step-by-step upstream interfaces (10x GEX)

`run_cellranger_workflow` plans/runs Cell Ranger count on its own; `plan_cellranger_workflow` / `execute_cellranger_workflow` are the equivalent plan + canonical-rebuild execution interfaces (also count only). All default to `run=False`; a dry run writes no files, starts no subprocesses and does not check whether tools are executable. Only an explicit `run=True` starts external computation.

```python
from sctidy.fastq.omics_workflow import run_cellranger_workflow
sample_id = "S1"
fastq_dir = "/data/S1_fastqs"
transcriptome = "/refs/cellranger"
output_dir = "/results/count"
count_plan = run_cellranger_workflow(sample_id, fastq_dir, transcriptome, output_dir)
# After checking the plan, run explicitly:
# count_result = run_cellranger_workflow(sample_id, fastq_dir, transcriptome, output_dir, run=True)
```

The filtered H5 produced by Cell Ranger already contains the expression matrix, barcodes and feature annotations; reading prefers it, and there is no need to export MTX or `meta.tsv.gz` separately. Cell Ranger native outputs (including the MTX and BAM it produces itself) are not deleted. `matrix_path` points to the H5 first (the expected path at the planning stage); there are also `bam`, `matrix_h5`, `matrix_dir`, `steps` and `tools`.

With existing Cell Ranger or STARsolo output, `load_samples({'S1': run_dir}, platform='10x_chromium', matrix=...)` reads it without running anything: `'filtered'` gives the same names and counts as the FASTQ backends once `min_cells=0, min_features=0` are passed (the `load_samples` defaults for `'filtered'` are 3 and 200, as Seurat `CreateSeuratObject` in the reference script; the FASTQ backends do not filter), and `'raw'` reads `outs/raw_feature_bc_matrix[.h5]` (STARsolo `Solo.out/Gene/raw`; all droplets, including empty ones) with the same obs, feature and counts conventions. Cell names are the barcodes (STARsolo barcodes get the Cell Ranger suffix `-1`, `obs['original_barcode']` keeps the STARsolo value), feature names are the Seurat names (symbols made unique) with the IDs in `var['gene_ids']`, as everywhere in scTidy. `import_cellranger_result` was removed in 0.4.0. The raw matrix is the unfiltered input of ambient RNA estimation ([AMBIENT_RNA.md](AMBIENT_RNA.md)). The filtered object records `raw_counts_path` in its provenance, or `None` if the run has no raw matrix. The raw matrix lists every barcode with counts, so it is large. On the public 10x PBMC 10k v3 H5 pair (2026-12-07, measured with the former `import_cellranger_result`; vendor H5 files only, scTidy did not run Cell Ranger), the raw import had 6,794,880 droplets × 33,538 genes. Reading both matrices took 47 s with a peak RSS of 5.7 GB. All 11,769 filtered cells were in the raw object with identical counts, and `estimate_ambient_profile` ran on the pair without renaming.

```python
from sctidy.io.object_io import load_samples
droplets = load_samples({"S1": "runs/S1"}, platform="10x_chromium", matrix="raw")  # read-only
```

With existing STARsolo output, read counts and the three splice matrices directly:

```python
from sctidy.fastq.starsolo_workflow import read_starsolo_velocity
obj = read_starsolo_velocity("/results/solo/S1", sample_id="S1")  # read-only; runs no external tools
adata = obj.adata  # layers: counts, spliced, unspliced, ambiguous
```

### Historical validation limits

The removed Cell Ranger + velocyto-run route once had synthetic tests with `53 passed`. That record applies only to the removed old scope and does not represent the current interface. (Running velocyto from FASTQ is gone; reading an existing velocyto loom is a separate, supported path via `velocity_loom.add_velocity_layers_from_loom`.) External tools were mocked only; no real FASTQ.


## Automatic resource resolution and manual limits

The shared API `fastq_resources.resolve_fastq_resources(...)` returns a JSON-serializable named dict. Cell Ranger, STARsolo, Space Ranger (Visium/Visium HD) and SAW (Stereo-seq) plans all provide this policy through `resources`, with a top-level `max_concurrent_samples=1` for the caller's queue to read. There is no background thread pool, and it cannot stop several independent processes from running at once; the caller must submit heavy FASTQ samples one at a time. On a 32 GB machine, running two heavy jobs at the same time is never recommended by default.

All GB here are 1024³ bytes (GiB), and samtools MB are 1024² bytes (MiB); they are not memory per core. `memory_gb=None` reads physical memory automatically (not currently free memory): Linux prefers `/proc/meminfo`, Darwin uses the system `sysctl`, and Windows uses GlobalMemoryStatusEx through the standard library ctypes. A read failure raises a clear error, with no fallback to an assumed 64GB. `total_memory_gb` can inject a physical capacity for tests/plans, without probing the real machine.

Tested: 32 GB RAM is the practical minimum for FASTQ upstream processing. Auto mode uses two tiers based on the detected physical capacity (GiB), both reserving 8 GiB:

| Detected physical capacity GiB | Tier label (`tier`) | Job budget `memory_gb` | Default `n_jobs` |
| --- | --- | --- | --- |
| < 28 | none; `ValueError` | n/a | n/a |
| 28 to < 56 | `'32 GB class'` | min(floor(total - 8), 24) | 4 |
| >= 56 | `'64 GB class (auto ceiling)'` | min(floor(total - 8), 56) | 8 |

Constants: `MIN_FASTQ_TOTAL_MEMORY_GB=28.0`, `FASTQ_TIER_64_MIN_GB=56.0`, `FASTQ_TIER_BUDGET_CAP_GB={32: 24, 64: 56}`, `MIN_FASTQ_MEMORY_BUDGET_GB=20`. Examples: 29.5 -> 21 GiB/`n_jobs=4`; 31.3 -> 23; 48 -> 24 (tier cap); 62.5 -> 54/`n_jobs=8`; 256 -> 56/`n_jobs=8` (tier cap). The 28 GiB floor lets nominal 32 GB machines that report slightly less than 32 GiB pass. Below 28 GiB an error is raised; the message gives the detected GiB and suggests: run upstream on a larger machine/server and then import the count matrices, pass `total_memory_gb` if detection is wrong, or pass an explicit `memory_gb` (>= 20) within a cgroup/scheduler limit. 16 GB personal computers should run upstream elsewhere and only import the matrices locally. WSL2: the Linux virtual machine must see at least 28 GiB; WSL2 gives the VM only part of host memory by default, so a 32 GB Windows host is not suitable. When the tier ceiling caps the budget or the default `n_jobs`, `reason` says so (for example "Auto budget capped at the 64 GB tier; set memory_gb/n_jobs explicitly to use more."). With `n_jobs=None` the default is the smaller of the tier value (2 in manual mode) and the number of CPUs available to this process (`os.sched_getaffinity(0)`, otherwise `os.cpu_count()`; if neither is available the tier value is used); the returned dict records `available_cpus`, and `reason` says so when the limit applies. An explicit `n_jobs` is kept unchanged; the returned dict and plans record it as `n_jobs`.

An explicit `memory_gb=20` triggers manual mode and is passed unchanged as the integer vendor parameter `--localmem 20`; positive finite decimals are rounded down and never exceed the user limit. Manual mode requires `memory_gb >= 20` (below that, `ValueError` with the same hints, without probing the host) and has no upper limit (for example `memory_gb=112, n_jobs=16` is used as is). Manual mode does not read physical memory and is not overridden by `total_memory_gb`; `total_memory_gb=None` means unknown and the reserve is 0, because the user gave a job limit, not the machine capacity. Explicit parameters such as n_jobs=2, memory_gb=64, bam_sort_memory_gb=4 are not rewritten.

Both auto and manual modes must produce BAM. scTidy removed the `create_bam` Python parameter; old keyword calls raise `TypeError` directly, and there is no compatibility switch. Cell Ranger / Space Ranger always pass the vendor flag `--create-bam true`; STARsolo always uses `--outSAMtype BAM SortedByCoordinate` and runs samtools quickcheck, index and idxstats. `create_bam=True` in the plan only describes the fixed output and cannot control execution; editing the plan also cannot bypass the canonical rebuild. Insufficient resources are clearly rejected; the budget is never lowered by skipping BAM. `run_cellranger_workflow`, `plan_cellranger_workflow` / `execute_cellranger_workflow`, the unified single-cell entry point and `backend='cellranger'` all run count only; STARsolo still produces Gene/Velocyto matrices, and the target does not change with the resource mode. SAW 8.3 defaults to `no_bam=False` and keeps the annotated BAM (after the run it checks that `outs/bam/annotated_bam/*.bam` exists, without parsing it); `no_bam=True` is an explicit SAW-only storage exemption and is recorded as `resources['create_bam']=False`. Spatial mock tests only check the software contract and do not represent real Space Ranger/SAW validation.

`resolve_fastq_resources` removed the `samtools_threads` / `samtools_memory_mb` parameters and return fields that only served the velocyto step; passing them raises `TypeError`, and the FASTQ entry points do not accept these two parameters either. STARsolo sorting defaults to min(4, budget/4) GB with a single sort thread; explicit values must not exceed half the budget. The reference budget check also adds the known total size of the `Genome+SA+SAindex` files, the required BAM sort budget and a 2GB minimum runtime workspace; reaching the job budget means rejection. Cell Ranger checks only these three files visible under transcriptome/star; unknown overhead for missing or other reference structures cannot be inferred. File sizes are only a lower bound; the actual RSS of indexing/decompression/counting can be higher. The policy is not a cgroup/hard RSS guarantee and cannot guarantee that vendor requirements are met; large references should move to a larger host as the vendor requires, instead of silently over-committing. It does not install tools, rebuild indexes, save automatically, or automatically detect FASTQ assay/chemistry.

```python
from sctidy.fastq.resources import resolve_fastq_resources
resources = resolve_fastq_resources(total_memory_gb=32)  # auto: 24 GiB, n_jobs=4, 1 sample, mandatory BAM
manual = resolve_fastq_resources(memory_gb=20, n_jobs=2)  # no host memory probe; mandatory BAM
# Space Ranger: plan_visium_workflow(..., total_memory_gb=32) -> --localcores 4 --localmem 24 on a host with >=4 CPUs
# SAW 8.3: plan_stereoseq_workflow(..., memory_gb=160, n_jobs=20) -> --threads-num=20 --memory=160
#   (--memory is SAW's Snakemake mem_gb pool; >= 70 required, so auto tiers are refused)
# Splice counts come from the STARsolo backend; check reference and actual peak RSS.
# plan = fastq_to_object(..., backend='starsolo', total_memory_gb=32)
```

## STARsolo and the unified backend contract

`backend` of `fastq_to_object` has no default and must be explicitly `'cellranger'`, `'starsolo'` or `'both'`. A single-backend run returns a sctidy_object; both runs Cell Ranger first and then STARsolo, one after the other, and returns `{'cellranger': sctidy_object, 'starsolo': sctidy_object}`, without mixing counts or splice layers across backends (only the STARsolo object has splice layers). both uses `output_dir/cellranger/sample` and `output_dir/starsolo/sample`; a single backend uses `output_dir/sample`. All inputs, tools, run directories and explicit save paths are pre-checked before any computation. If the second route fails, a clear error is raised; the native outputs of the first route and any objects already saved explicitly are kept, and no transactional rollback is claimed.

The default `run=False` writes no files, runs no subprocesses and does not require tools to be installed. After STARsolo successfully produces a coordinate-sorted BAM, the workflow uses the top-level `samtools` (default `samtools`) to run `quickcheck`, `index -@ N -b BAM BAM.bai` and `idxstats` for validation; the BAI is always `Aligned.sortedByCoord.out.bam.bai`, and on failure an error is raised and the BAM is kept. Extra index threads follow the core budget as `max(0, n_jobs-1)`. `read_starsolo_velocity` only reads existing results and does not create an index; a historical BAM without a BAI can still be imported. STARsolo needs an explicit `starsolo_genome_dir` (not the Cell Ranger transcriptome; compatibility is never inferred automatically), an uncompressed `.txt` `starsolo_whitelist`, and `starsolo_chemistry='10x_3prime_v2'` or `'10x_3prime_v3'`. Unknown chemistry is not guessed; 5prime is not validated and is rejected. `starsolo_strand` is explicitly Forward (default), Reverse or Unstranded. The STAR path can be given with `star`; a modern STAR that supports Velocyto/EmptyDrops_CR is required, the release 2.7.11b is recommended, and the old 2.7.2a bundled with Cell Ranger is not used. The STAR genome index must be compatible with the STAR binary version that runs; for example, an old index built by Cell Ranger (versionGenome 2.7.1a) may be rejected by STAR 2.7.11b. The workflow does not automatically rebuild or modify any reference index; the user must provide a compatible index.

```python
from sctidy.fastq.omics_workflow import fastq_to_object
sample_id = "S1"
fastq_dir = "/data/S1_fastqs"
transcriptome = None  # STARsolo does not access the Cell Ranger reference
output_dir = "/results/solo"
starsolo_genome_dir = "/refs/STAR-2.7.11b-index"
starsolo_whitelist = "/refs/3M-february-2018.txt"
starsolo_chemistry = "10x_3prime_v3"  # must be confirmed from experiment information, not guessed automatically
plan = fastq_to_object(sample_id, fastq_dir, transcriptome, output_dir,
    backend='starsolo', starsolo_genome_dir=starsolo_genome_dir,
    starsolo_whitelist=starsolo_whitelist,
    starsolo_chemistry=starsolo_chemistry, run=False)
plan
# After checking the plan, run explicitly with the same arguments and run=True; only output_h5ad saves.

transcriptome = "/refs/cellranger"
plan_both = fastq_to_object(sample_id, fastq_dir, transcriptome, "/results/both",
    backend='both', starsolo_genome_dir=starsolo_genome_dir,
    starsolo_whitelist=starsolo_whitelist, starsolo_chemistry=starsolo_chemistry,
    output_h5ad={'cellranger': '/results/cr.h5ad', 'starsolo': '/results/solo.h5ad'},
    run=False)
# run=True returns results; results['cellranger'].adata (counts only) and results['starsolo'].adata are independent.
```

For both, output_h5ad must be a mapping with exactly the two backend keys (or nothing is saved); the two paths may not be the same and may not overwrite. A single backend can take a path. Parent directories must already exist. The new module exposes `plan_starsolo_workflow`, `run_starsolo` (plan only by default) and `read_starsolo_velocity` (read only, runs no external tools; can save explicitly, overwrite=False).

STAR uses comma-separated lists with R2 first and R1 second, paired by lane/chunk; files must be consistently plain or gzip, and duplicate slots after removing the compression suffix are rejected. CB 16, UMI v2=10/v3=12, barcode read length 0, Gene+Velocyto, EmptyDrops_CR, coordinate-sorted BAM, NoSharedMemory. The index must already have Genome/SA/SAindex/genomeParameters.txt; no index is built. Resources are decided by the shared resolver above; with BAM enabled, sorting is single-threaded and uses no more than half the budget. If the main index file sizes plus sort memory and workspace reach the budget, the run is conservatively rejected; file size is not RSS, and these parameters are not a hard limit on total RAM. Subprocesses use shell=False, streamed logs and local numeric-library threads of 1, with the minimal allowlisted environment described above (STAR `Log.out` has no environment dump, so there is no log cleanup).

Reading treats the cell and feature IDs of the `Solo.out/Gene/filtered` counts as authoritative. It first uses the existing `Solo.out/Velocyto/filtered` with the three required layers spliced/unspliced/ambiguous, subset and reordered by IDs on both axes; only when the whole filtered directory is missing is `Solo.out/Velocyto/raw` used. If filtered exists but is corrupt, missing files or missing target IDs, an error is raised with no fallback to raw. Output validation after the run uses the same selection strategy and does not require an unused raw to exist. It supports gzip MTX/side tables and 2/3-column features and always stays sparse. Target IDs are checked strictly: no matching by symbol, no stripping of barcode/Ensembl suffixes, no made-up zero layers; duplicate symbols are kept. X/counts are Gene counts and are not required to equal the sum of the splice layers. It keeps the original barcode, `obs['sample_id']` and gene_ids/gene_symbols var. obs names get the GEM suffix by the Cell Ranger convention: barcodes that STARsolo writes without a suffix get `-1` appended in the obs names (those that already have a `-digits` suffix are unchanged); `original_barcode` keeps the STARsolo original value (matching the BAM CB tag), and the number of appended suffixes is recorded in provenance as `obs_barcode_suffix_added_cells`, so the two objects from `backend='both'` can be aligned directly by obs name. All sources are registered as counts, and the splice counting_definition describes the actual filtered/raw scope.

In provenance, `velocity_matrix_scope` is `filtered` or `raw`; `extra_velocity_cell_count` / `extra_velocity_gene_count` are the numbers of IDs in the selected source beyond the Gene/filtered target IDs; huge lists of extra barcode/feature strings are not stored. The version is read from a recognizable `STAR version=...` (or colon) line at the start of STAR Log.out; if missing it is unknown; --version is not called separately. The standalone reader does not guess the protocol from the UMI length, `protocol='unknown'`; when recognizable it only records `observed_umi_length`. When run through the unified entry point, the user's explicit starsolo_chemistry is registered. Commands/reference/protocol/paths/definitions are stored in uns['sctidy']['fastq_workflow']; no velocity model is produced.

Validation by actually running STAR 2.7.11b through the unified entry point: using the tinygex L001230610 FASTQ reads and an independent compatible tiny reference, STARsolo completed and gave 1088 cells, 273 genes and 195606 BAM records; about 103 seconds, peak child RSS 720360 KiB. The output h5ad was saved and read back with every layer matching, and the original FASTQ hashes were unchanged. These memory figures apply only to the tiny reference and are not used to predict memory needs for a human reference.
