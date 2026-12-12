"""Explicit Space Ranger and SAW 8.3 FASTQ planning/execution adapters.

These adapters only orchestrate vendor executables. They do not implement alignment.
"""
from copy import deepcopy
from pathlib import Path
import re, shutil, subprocess, os

from sctidy.io.spatial_io import read_visium, read_visium_hd, read_stereoseq
from sctidy.fastq.resources import resolve_fastq_resources, _reject_renamed_plan_fields
from sctidy.core._threads import single_threaded
from sctidy._utils import vendor_env as _vendor_env
from sctidy.core._boundary import sctidy_io
from sctidy.fastq.resources import _reference_bytes  # noqa: F401  (shared helper)
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from sctidy.core.tidy_object import sctidy_object
    from sctidy.core.tidy_dict import sctidy_dict

_SAFE = re.compile(r'^[A-Za-z0-9_-]+$')
_FASTQ = re.compile(r'(?P<sample>.+)_S\d+_L\d{3}_R(?P<read>[12])_\d{3}\.fastq(?:\.gz)?$', re.I)
# Illumina index reads (I1/I2) from bcl2fastq / mkfastq; tolerated, never paired.
_INDEX_FASTQ = re.compile(r'^.+_S\d+_L\d{3}_I[12]_\d{3}\.fastq(?:\.gz)?$', re.I)


def _id(x, name):
    if not isinstance(x, str) or not _SAFE.fullmatch(x):
        raise ValueError(f'{name} must contain only ASCII letters, digits, underscore, hyphen')
    return x


def _file(x, name, suffix=None):
    p = Path(x).resolve()
    if not p.is_file(): raise FileNotFoundError(p)
    if suffix and p.suffix.lower() not in suffix: raise ValueError(f'{name} must be {suffix}')
    return p


def _fastq(fastq_dir, sample_id):
    root = Path(fastq_dir).resolve()
    if not root.is_dir(): raise FileNotFoundError(root)
    found = {}
    for p in sorted(root.iterdir()):
        if not p.is_file() or not p.name.lower().endswith(('.fastq', '.fastq.gz', '.fq', '.fq.gz')): continue
        if _INDEX_FASTQ.fullmatch(p.name): continue
        m = _FASTQ.fullmatch(p.name)
        if not m: raise ValueError(f'unsupported FASTQ filename {p.name!r}')
        if m['sample'] != sample_id and m['sample'].startswith(sample_id):
            raise ValueError('Space Ranger sample prefix would also select another sample; separate FASTQ directories')
        if m['sample'] == sample_id:
            key = p.name.replace(f"_R{m['read']}_", '_R_').lower().removesuffix('.gz') + m['read']
            if key in found: raise ValueError('duplicate FASTQ lane/chunk')
            found[key] = (m['read'], p)
    pairs = {}
    for key, (read, p) in found.items(): pairs.setdefault(key[:-1], {})[read] = p
    if not pairs or any(set(v) != {'1','2'} for v in pairs.values()):
        raise ValueError('FASTQ R1/R2 lane/chunk files must be paired')
    return root, sorted(pairs.values(), key=lambda x: str(x['1']))


def _common(sample_id, fastq_dir, output_dir, n_jobs):
    _id(sample_id, 'sample_id')
    if type(n_jobs) is not int or n_jobs < 1: raise ValueError('n_jobs must be a positive integer')
    fq, pairs = _fastq(fastq_dir, sample_id)
    out = Path(output_dir).resolve(); run = out / sample_id
    if out.exists() or out.is_symlink(): raise FileExistsError(out)
    return fq, pairs, out, run


def _resources(n_jobs, memory_gb, total_memory_gb, reference_index_bytes=0, name='n_jobs'):
    """Resolve the single-sample budget; an explicit n_jobs keeps its strict int check."""
    if n_jobs is not None and (type(n_jobs) is not int or n_jobs < 1): raise ValueError(f'{name} must be a positive integer')
    return resolve_fastq_resources(memory_gb=memory_gb, total_memory_gb=total_memory_gb, n_jobs=n_jobs,
                                   reference_index_bytes=reference_index_bytes)


def _resources_match(plan):
    """A plan's recorded resources must agree with the canonical core/memory fields."""
    r = plan.get('resources')
    return isinstance(r, dict) and r.get('n_jobs') == plan.get('n_jobs') and r.get('memory_gb') == plan.get('memory_gb')


def _space_plan(sample_id, fastq_dir, output_dir, *, assay, transcriptome, slide, area, image,
                probe_set=None, spaceranger='spaceranger', n_jobs=None, memory_gb=None, total_memory_gb=None,
                slidefile=None, cytaimage=None):
    if assay not in ('visium_fresh_frozen', 'visium_hd_probe'): raise ValueError('unsupported assay')
    resources = _resources(n_jobs, memory_gb, total_memory_gb, _reference_bytes(transcriptome))
    n_jobs, memory_gb = resources['n_jobs'], resources['memory_gb']
    fq, pairs, out, run = _common(sample_id, fastq_dir, output_dir, n_jobs)
    ref = Path(transcriptome).resolve()
    if not ref.is_dir(): raise FileNotFoundError(ref)
    slide = _id(slide, 'slide'); area = _id(area, 'area')
    image = _file(image, 'image', {'.tif', '.tiff', '.jpg', '.jpeg'})
    slidefile = str(_file(slidefile, 'slidefile')) if slidefile is not None else None
    cytaimage = str(_file(cytaimage, 'cytaimage', {'.tif', '.tiff'})) if cytaimage is not None else None
    if assay == 'visium_hd_probe':
        if probe_set is None or cytaimage is None: raise ValueError('Visium HD probe-based assay requires explicit probe_set and CytAssist cytaimage')
        probe = str(_file(probe_set, 'probe_set'))
    else:
        if probe_set is not None: raise ValueError('probe_set is not valid for fresh-frozen polyA assay')
        probe = None
    argv = [str(spaceranger), 'count', '--id', sample_id, '--fastqs', str(fq), '--sample', sample_id,
            '--transcriptome', str(ref), '--slide', slide, '--area', area, '--image', str(image),
            '--localcores', str(n_jobs), '--localmem', str(memory_gb), '--create-bam', 'true']
    if probe: argv += ['--probe-set', probe]
    if slidefile: argv += ['--slidefile', slidefile]
    if cytaimage: argv += ['--cytaimage', cytaimage]
    return {'backend':'spaceranger', 'assay':assay, 'sample_id':sample_id, 'fastq_dir':str(fq),
            'transcriptome':str(ref), 'slide':slide, 'area':area, 'image':str(image), 'probe_set':probe,
            'n_jobs':n_jobs, 'memory_gb':memory_gb, 'resources':resources, 'create_bam':True, 'slidefile':slidefile, 'cytaimage':cytaimage, 'output_dir':str(out), 'run_dir':str(run),
            'outs_dir':str(run/'outs'), 'bam':str(run/'outs'/'possorted_genome_bam.bam'),
            'tools':{'spaceranger':str(spaceranger)},
            'steps':[{'stage':'spaceranger_count','argv':argv,'cwd':str(out)}]}


@sctidy_io
@single_threaded
def plan_visium_workflow(sample_id, fastq_dir, output_dir, *, transcriptome, slide, area, image,
                         spaceranger='spaceranger', n_jobs=None, memory_gb=None, total_memory_gb=None,
                         slidefile=None) -> 'sctidy_dict':
    """Plan Visium fresh-frozen polyA (not FFPE/probe-based).

    ``n_jobs``/``memory_gb``/``total_memory_gb`` follow ``resolve_fastq_resources``
    (as for Cell Ranger) and become ``--localcores``/``--localmem``; the
    ``resources`` policy is recorded in the plan.

    Parameters
    ----------
    sample_id : required
        Sample name (ASCII letters, digits, underscore, hyphen); used for ``--id`` and ``--sample``
        and must not be a prefix of another sample in the same FASTQ directory.
    fastq_dir : required
        Existing FASTQ directory.
    output_dir : required
        Output root; must not already exist. The run directory is ``<output_dir>/<sample_id>``.
    transcriptome : required
        Existing Space Ranger reference directory (``--transcriptome``).
    slide : required
        Slide serial (``--slide``); letters, digits, underscore, hyphen.
    area : required
        Capture area (``--area``); letters, digits, underscore, hyphen.
    image : required
        Existing microscope image (``--image``); ``.tif``, ``.tiff``, ``.jpg`` or ``.jpeg``.
    spaceranger : default 'spaceranger'
        Space Ranger executable name or path.
    n_jobs : default None
        ``--localcores``; resolved with ``resolve_fastq_resources``. Explicit values must be
        positive integers.
    memory_gb : default None
        ``--localmem`` (GiB); resolved with ``resolve_fastq_resources`` (explicit value selects
        manual mode).
    total_memory_gb : default None
        Physical RAM override for auto resource mode.
    slidefile : default None
        Optional existing local slide design file (``--slidefile``, GPR/VLF); when omitted, Space
        Ranger's own slide-design retrieval applies.

    Returns
    -------
    ``dict`` plan with keys ``backend`` (``'spaceranger'``), ``assay`` (``'visium_fresh_frozen'``),
    ``sample_id``, ``fastq_dir``, ``transcriptome``, ``slide``, ``area``, ``image``, ``probe_set``
    (``None``), ``n_jobs``, ``memory_gb``, ``resources``, ``create_bam``, ``slidefile``,
    ``cytaimage``, ``output_dir``, ``run_dir``, ``outs_dir``, ``bam``, ``tools`` and ``steps`` (one
    ``spaceranger_count`` argv step).

    Examples
    --------
    >>> from sctidy.fastq.spatial_fastq import plan_visium_workflow
    >>> plan = plan_visium_workflow('S1', 'fastq/', 'spaceranger_runs/', transcriptome='refdata-gex-GRCh38-2020-A', slide='V19L01-041', area='C1', image='tissue_HE.tif')
    """
    return _space_plan(sample_id, fastq_dir, output_dir, assay='visium_fresh_frozen', transcriptome=transcriptome,
                       slide=slide, area=area, image=image, spaceranger=spaceranger, n_jobs=n_jobs,
                       memory_gb=memory_gb, total_memory_gb=total_memory_gb, slidefile=slidefile)


@sctidy_io
@single_threaded
def plan_visium_hd_workflow(sample_id, fastq_dir, output_dir, *, transcriptome, slide, area, image, probe_set,
                            cytaimage, bin_size, spaceranger='spaceranger', n_jobs=None, memory_gb=None,
                            total_memory_gb=None, slidefile=None) -> 'sctidy_dict':
    """Plan Visium HD probe-based count; resources as in ``plan_visium_workflow``.

    Parameters
    ----------
    sample_id : required
        As in ``plan_visium_workflow``.
    fastq_dir : required
        As in ``plan_visium_workflow``.
    output_dir : required
        As in ``plan_visium_workflow``.
    transcriptome : required
        As in ``plan_visium_workflow``.
    slide : required
        As in ``plan_visium_workflow``.
    area : required
        As in ``plan_visium_workflow``.
    image : required
        As in ``plan_visium_workflow``.
    probe_set : required
        Required existing probe-set file (``--probe-set``).
    cytaimage : required
        Required existing CytAssist image (``--cytaimage``); ``.tif`` or ``.tiff``.
    bin_size : required
        Square-bin size in micrometers read after the run: ``2``, ``8`` or ``16``.
    spaceranger : default 'spaceranger'
        As in ``plan_visium_workflow``.
    n_jobs : default None
        As in ``plan_visium_workflow``.
    memory_gb : default None
        As in ``plan_visium_workflow``.
    total_memory_gb : default None
        As in ``plan_visium_workflow``.
    slidefile : default None
        As in ``plan_visium_workflow``.

    Returns
    -------
    ``dict`` plan with the keys of ``plan_visium_workflow`` (``assay='visium_hd_probe'``,
    ``probe_set`` and ``cytaimage`` set) plus ``bin_size``.

    Examples
    --------
    >>> from sctidy.fastq.spatial_fastq import plan_visium_hd_workflow
    >>> plan = plan_visium_hd_workflow('S1', 'fastq/', 'spaceranger_runs/', transcriptome='refdata-gex-GRCh38-2020-A', slide='H1-YD7CDZK', area='A1', image='tissue_HE.tif',
    ...                                probe_set='Visium_Human_Transcriptome_Probe_Set_v2.0.csv', cytaimage='cytassist.tif', bin_size=8)
    """
    if isinstance(bin_size, bool) or bin_size not in (2, 8, 16): raise ValueError('bin_size must be 2, 8 or 16')
    p = _space_plan(sample_id, fastq_dir, output_dir, assay='visium_hd_probe', transcriptome=transcriptome,
                    slide=slide, area=area, image=image, probe_set=probe_set, spaceranger=spaceranger,
                    n_jobs=n_jobs, memory_gb=memory_gb, total_memory_gb=total_memory_gb,
                    slidefile=slidefile, cytaimage=cytaimage)
    p['bin_size'] = bin_size
    return p


def _run_space(plan, *, hd=False, run=False, matrix_file=None, positions_file=None, load_images=False):
    if type(run) is not bool: raise ValueError('run must be bool')
    # Platform/assay agreement is checked for dry runs too.
    if (plan.get('assay') == 'visium_hd_probe') != hd:
        raise ValueError(f"platform={'visium_hd' if hd else 'visium'!r} does not match plan assay {plan.get('assay')!r}")
    if plan.get('assay') not in ('visium_hd_probe','visium_fresh_frozen'):
        raise ValueError('unsupported assay')
    if not run: return plan
    _reject_renamed_plan_fields(plan, 'plan_visium_hd_workflow' if hd else 'plan_visium_workflow')
    p = _canonical_space(plan)
    # The canonical rebuild uses the plan's explicit n_jobs/memory_gb (manual mode),
    # so the original auto/manual resources record is checked for agreement instead.
    if not _resources_match(plan) or {k: v for k, v in p.items() if k != 'resources'} != {
            k: plan[k] for k in p if k != 'resources'}:
        raise ValueError('workflow plan does not match canonical plan')
    exe = shutil.which(plan['tools']['spaceranger'])
    if not exe: raise FileNotFoundError(f"required executable not found: {plan['tools']['spaceranger']}")
    env = _vendor_env.vendor_env(martian=True)
    version = subprocess.run([exe, '--version'], capture_output=True, text=True, shell=False, timeout=30, env=env)
    match = re.search(r'spaceranger[- ]+(\d+)\.(\d+)', version.stdout + version.stderr, re.I)
    # 3.1.x-3.x: CLI contract; 4.1.0: real execution validated 2026-11-28.
    if version.returncode or not match or int(match[1]) not in (3, 4) or int(match[2]) < 1:
        raise RuntimeError('requires Space Ranger 3.1.x–3.x or 4.1.x–4.x CLI; other versions unvalidated')
    help_result = subprocess.run([exe, 'count', '--help'], capture_output=True, text=True, shell=False, timeout=30, env=env)
    for flag in (x for x in plan['steps'][0]['argv'] if x.startswith('--')):
        if help_result.returncode or flag not in help_result.stdout + help_result.stderr:
            raise RuntimeError(f'Space Ranger CLI lacks required flag {flag}')
    out = Path(plan['output_dir']); out.mkdir(parents=True, exist_ok=False)
    log = out / 'logs' / f"{plan['sample_id']}_spaceranger.log"; log.parent.mkdir(exist_ok=True)
    argv = list(plan['steps'][0]['argv']); argv[0] = str(Path(exe).resolve())
    with log.open('x') as stream:
        stream.write('$ ' + ' '.join(argv) + '\n'); stream.flush()
        try:
            r = subprocess.run(argv, cwd=out, stdout=stream, stderr=subprocess.STDOUT, shell=False, env=env)
        finally:
            # Martian dumps [environ] NAME=value lines into _log and its .mri.tgz copy.
            redaction = _vendor_env.redact_martian_logs(plan['run_dir'], plan['sample_id'])
    if r.returncode:
        raise RuntimeError(f'Space Ranger failed; native outputs retained; environment values redacted in '
                           f'{_vendor_env.total_redacted(redaction)} Martian log lines; see {log}')
    if not Path(plan['outs_dir']).is_dir(): raise RuntimeError('Space Ranger outs directory missing')
    if not Path(p['bam']).is_file(): raise RuntimeError('Space Ranger BAM output missing')
    reader = read_visium_hd if hd else read_visium
    kwargs = dict(sample_id=plan['sample_id'], matrix_file=matrix_file, positions_file=positions_file, load_images=load_images)
    if hd: kwargs['bin_size'] = plan['bin_size']
    try:
        result = reader(plan['outs_dir'], **kwargs)
        if result.n_obs == 0 or result.n_vars == 0: raise ValueError('empty matrix axes')
    except Exception as exc:
        with log.open('a') as stream: stream.write(f'\nOutput validation failed: {exc}\n')
        raise RuntimeError(f'Space Ranger output validation failed; retained log: {log}') from exc
    plan = deepcopy(plan); plan['steps'][0]['returncode'] = 0; plan['log'] = str(log)
    plan['log_redaction'] = redaction
    plan['verified_output'] = {'n_obs':result.n_obs, 'n_vars':result.n_vars}
    plan['status'] = 'validated'
    return plan


@sctidy_io
@single_threaded
def import_visium_result(outs_dir, *, sample_id, matrix_file, **kwargs) -> 'sctidy_object':
    """Explicit in-memory import after raw processing; no H5AD save.

    Parameters
    ----------
    outs_dir : required
        Space Ranger ``outs`` directory.
    sample_id : required
        Sample name passed to ``read_visium``.
    matrix_file : required
        Matrix to read, passed to ``read_visium`` (``None`` auto-selects only when exactly one
        filtered H5/MTX exists).
    **kwargs
        Forwarded to ``read_visium`` (``library_id``, ``tissue_only``, ``positions_file``,
        ``load_images``, ``image_resolution``).

    Returns
    -------
    ``sctidy_object`` as returned by ``read_visium``.

    Examples
    --------
    >>> from sctidy.fastq.spatial_fastq import import_visium_result
    >>> adata = import_visium_result('spaceranger_runs/S1/outs', sample_id='S1', matrix_file='filtered_feature_bc_matrix.h5')
    """
    return read_visium(outs_dir, sample_id=sample_id, matrix_file=matrix_file, **kwargs)


@sctidy_io
@single_threaded
def import_visium_hd_result(outs_dir, *, sample_id, bin_size, matrix_file, **kwargs) -> 'sctidy_object':
    """Explicit in-memory import of one Visium HD square-bin output via ``read_visium_hd``; nothing is
    saved.

    Parameters
    ----------
    outs_dir : required
        Space Ranger ``outs``, ``binned_outputs`` or ``square_<NNN>um`` directory.
    sample_id : required
        Sample name passed to ``read_visium_hd``.
    bin_size : required
        Bin size in micrometers (``2``, ``8`` or ``16``), passed to ``read_visium_hd``.
    matrix_file : required
        Matrix to read, passed to ``read_visium_hd``.
    **kwargs
        Forwarded to ``read_visium_hd`` (``library_id``, ``tissue_only``, ``positions_file``,
        ``load_images``, ``image_resolution``).

    Returns
    -------
    ``sctidy_object`` as returned by ``read_visium_hd``.

    Examples
    --------
    >>> from sctidy.fastq.spatial_fastq import import_visium_hd_result
    >>> adata = import_visium_hd_result('spaceranger_runs/S1/outs', sample_id='S1', bin_size=8, matrix_file='filtered_feature_bc_matrix.h5')
    """
    return read_visium_hd(outs_dir, sample_id=sample_id, bin_size=bin_size, matrix_file=matrix_file, **kwargs)


def _canonical_space(p):
    args = dict(sample_id=p['sample_id'], fastq_dir=p['fastq_dir'], output_dir=p['output_dir'], transcriptome=p['transcriptome'],
                slide=p['slide'], area=p['area'], image=p['image'], spaceranger=p['tools']['spaceranger'], n_jobs=p['n_jobs'], memory_gb=p['memory_gb'], slidefile=p['slidefile'])
    if p['assay'] == 'visium_hd_probe': args.update(probe_set=p['probe_set'], bin_size=p['bin_size'], cytaimage=p['cytaimage'])
    return (plan_visium_hd_workflow(**args) if p['assay']=='visium_hd_probe' else plan_visium_workflow(**args))


_VISIUM_PLATFORMS = ('visium', 'visium_hd')


@sctidy_io
@single_threaded
def execute_visium_workflow(plan, *, platform, run=False, matrix_file=None, positions_file=None,
                            load_images=True):
    """Execute a Space Ranger plan from plan_visium_workflow / plan_visium_hd_workflow.

    ``platform`` ('visium' or 'visium_hd') is required and must match the plan's
    assay; it is never inferred. The plan is rebuilt canonically before running,
    and native output is validated through the matching reader (read_visium or
    read_visium_hd with the plan's bin_size). ``run=False`` returns the plan.

    Parameters
    ----------
    plan : required
        Plan ``dict`` from ``plan_visium_workflow`` / ``plan_visium_hd_workflow``.
    platform : required
        Required; ``'visium'`` or ``'visium_hd'``, must match the plan's assay (never inferred).
    run : default False
        Bool; ``False`` returns the plan unchanged (after the ``platform``/assay check).
    matrix_file : default None
        Matrix file passed to the validating reader.
    positions_file : default None
        Positions file passed to the validating reader.
    load_images : default True
        Passed to the validating reader (``load_images``).

    Returns
    -------
    ``sctidy_dict``: with ``run=False``, the input plan; with ``run=True``, a copy of the plan with
    ``steps[0]['returncode']``, ``log``, ``log_redaction``, ``verified_output`` (``n_obs``,
    ``n_vars``) and ``status='validated'``.

    Examples
    --------
    >>> from sctidy.fastq.spatial_fastq import plan_visium_workflow, execute_visium_workflow
    >>> plan = plan_visium_workflow('S1', 'fastq/', 'spaceranger_runs/', transcriptome='refdata-gex-GRCh38-2020-A', slide='V19L01-041', area='C1', image='tissue_HE.tif')
    >>> plan = execute_visium_workflow(plan, platform='visium', run=True)
    """
    if platform not in _VISIUM_PLATFORMS:
        raise ValueError(f"platform must be 'visium' or 'visium_hd'; got {platform!r}")
    return _run_space(plan, hd=platform == 'visium_hd', run=run, matrix_file=matrix_file,
                      positions_file=positions_file, load_images=load_images)


@sctidy_io
@single_threaded
def run_visium_workflow(*args, run=False, matrix_file=None, positions_file=None, load_images=True, **kwargs) -> 'sctidy_dict':
    """``plan_visium_workflow`` followed by the execution step of ``execute_visium_workflow``
    (platform ``'visium'``).

    Parameters
    ----------
    *args
        Positional arguments forwarded to ``plan_visium_workflow``.
    run : default False
        Bool; ``False`` returns the plan only.
    matrix_file : default None
        As in ``execute_visium_workflow``.
    positions_file : default None
        As in ``execute_visium_workflow``.
    load_images : default True
        As in ``execute_visium_workflow``.
    **kwargs
        Keyword arguments forwarded to ``plan_visium_workflow``.

    Returns
    -------
    the plan ``dict``, or the validated plan copy when ``run=True`` (see
    ``execute_visium_workflow``).

    Examples
    --------
    >>> from sctidy.fastq.spatial_fastq import run_visium_workflow
    >>> plan = run_visium_workflow('S1', 'fastq/', 'spaceranger_runs/', transcriptome='refdata-gex-GRCh38-2020-A', slide='V19L01-041', area='C1', image='tissue_HE.tif', run=True)
    """
    return _run_space(plan_visium_workflow(*args, **kwargs), run=run, matrix_file=matrix_file, positions_file=positions_file, load_images=load_images)

@sctidy_io
@single_threaded
def run_visium_hd_workflow(*args, run=False, matrix_file=None, positions_file=None, load_images=True, **kwargs) -> 'sctidy_dict':
    """``plan_visium_hd_workflow`` followed by the execution step of ``execute_visium_workflow``
    (platform ``'visium_hd'``).

    Parameters
    ----------
    *args
        Positional arguments forwarded to ``plan_visium_hd_workflow``.
    run : default False
        Bool; ``False`` returns the plan only.
    matrix_file : default None
        As in ``execute_visium_workflow``.
    positions_file : default None
        As in ``execute_visium_workflow``.
    load_images : default True
        As in ``execute_visium_workflow``.
    **kwargs
        Keyword arguments forwarded to ``plan_visium_hd_workflow``.

    Returns
    -------
    the plan ``dict``, or the validated plan copy when ``run=True`` (see
    ``execute_visium_workflow``).

    Examples
    --------
    >>> from sctidy.fastq.spatial_fastq import run_visium_hd_workflow
    >>> plan = run_visium_hd_workflow('S1', 'fastq/', 'spaceranger_runs/', transcriptome='refdata-gex-GRCh38-2020-A', slide='H1-YD7CDZK', area='A1', image='tissue_HE.tif',
    ...                                probe_set='Visium_Human_Transcriptome_Probe_Set_v2.0.csv', cytaimage='cytassist.tif', bin_size=8, run=True)
    """
    return _run_space(plan_visium_hd_workflow(*args, **kwargs), hd=True, run=run, matrix_file=matrix_file, positions_file=positions_file, load_images=load_images)




# ---------------------------------------------------------------------------
# Stereo-seq: SAW 8.3 ``saw count`` (transcriptomics)
# ---------------------------------------------------------------------------
# Pinned release series. 8.3.0 is the version validated by a real run
# (2026-11-28, chip SS200000135TL_D1); other series are refused.
SAW_VERSION_SERIES = (8, 3)
# SAW 8.3 passes --memory to Snakemake as the global ``--resources mem_gb``
# pool; a job whose declared mem_gb exceeds the pool aborts the run. The largest
# fixed transcriptomics declaration in SAW 8.3.0 config/resources.yaml is
# ``annotation: mem_gb: 70``. Alignment declares a data-dependent value read
# from the CIDCount file, so a larger --memory can still be required.
SAW_MIN_MEMORY_GB = 70
SAW_READ_MATRICES = ('tissue', 'raw')
# SAW builds internal shell command strings from these paths; refuse others.
_SAW_PATH = re.compile(r'[A-Za-z0-9_./-]+')
_SAW_TOKEN = re.compile(r'[A-Za-z0-9_.-]+')
_SAW_KIT = re.compile(r'[A-Za-z0-9][A-Za-z0-9 ._-]*')
_SAW_SEQ = re.compile(r'[A-Za-z0-9_.+,-]+')
# SAW 8.3 FASTQ naming: config/count.smk uses basename.split('.')[0] as the
# lane sample, and config/base.smk rule ``map`` pairs '<stem>_1'/'<stem>_R1'
# with '<stem>_2.fq.gz'/'<stem>_R2.fq.gz'.
_SAW_FASTQ = re.compile(r'(?P<stem>[A-Za-z0-9_-]+)_(?P<read>R?[12])\.fq\.gz')


def _saw_path(path, name):
    if not _SAW_PATH.fullmatch(str(path)):
        raise ValueError(f'{name} path must contain only ASCII letters, digits, "_", ".", "/", "-"; '
                         'SAW 8.3 builds internal shell commands from it')
    return str(path)


def _saw_text(value, name, pattern):
    if not isinstance(value, str) or not pattern.fullmatch(value) or value != value.strip():
        raise ValueError(f'{name} must be an explicit string matching {pattern.pattern}')
    return value


def _saw_fastqs(fastq_r1, fastq_r2, stage_dir):
    """Validate explicit R1/R2 lists against SAW 8.3 discovery and pairing rules."""
    if (not isinstance(fastq_r1, (list, tuple)) or not isinstance(fastq_r2, (list, tuple))
            or not fastq_r1 or len(fastq_r1) != len(fastq_r2)):
        raise ValueError('explicit, non-empty, equal-length fastq_r1/fastq_r2 lists are required '
                         '(single-read Q4 layouts are not supported)')
    r1, r2 = [], []
    for reads, out, wanted in ((fastq_r1, r1, ('1', 'R1')), (fastq_r2, r2, ('2', 'R2'))):
        for x in reads:
            if not isinstance(x, (str, os.PathLike)): raise TypeError('FASTQ paths must be str or PathLike')
            p = Path(os.path.abspath(x))
            if not p.is_file(): raise FileNotFoundError(p)
            m = _SAW_FASTQ.fullmatch(p.name)
            if not m or m['read'] not in wanted:
                raise ValueError(f'FASTQ name {p.name!r} must be <stem>_{wanted[0]}.fq.gz or '
                                 f'<stem>_{wanted[1]}.fq.gz (stem: letters, digits, "_", "-")')
            out.append(str(p))
    names = [Path(x).name for x in r1 + r2]
    if len(set(names)) != len(names): raise ValueError('FASTQ basenames must be distinct (staged into one folder)')
    for a, b in zip(r1, r2):
        ma, mb = _SAW_FASTQ.fullmatch(Path(a).name), _SAW_FASTQ.fullmatch(Path(b).name)
        if ma['stem'] != mb['stem'] or ma['read'][:-1] != mb['read'][:-1]:
            raise ValueError(f'FASTQ pair {Path(a).name!r}/{Path(b).name!r} does not match by stem and read suffix')
    # Reproduce SAW's own selection on the staged paths (base.smk rule ``map``):
    # each lane must select exactly its own R1 and R2.
    s1 = [str(Path(stage_dir) / Path(x).name) for x in r1]
    s2 = [str(Path(stage_dir) / Path(x).name) for x in r2]
    for own1, own2 in zip(s1, s2):
        sample = Path(own1).name.split('.')[0]
        hit1 = [f for f in s1 if sample in f]
        hit2 = [f for f in s2 if (sample.endswith('_1') and f.endswith(sample.rsplit('_1', 1)[0] + '_2.fq.gz'))
                or (sample.endswith('_R1') and f.endswith(sample.rsplit('_R1', 1)[0] + '_R2.fq.gz'))]
        if hit1 != [own1] or hit2 != [own2]:
            raise ValueError(f'SAW 8.3 would not pair lane {sample!r} uniquely; rename the FASTQ files')
    return r1, r2, s1, s2


@sctidy_io
@single_threaded
def plan_stereoseq_workflow(sample_id, output_dir, *, saw, chip_sn, chip_mask, fastq_r1, fastq_r2,
                            kit_version, sequencing_type, organism, tissue, reference,
                            n_jobs=None, memory_gb=None, total_memory_gb=None, rrna_remove=False,
                            uniquely_mapped_only=False, no_bam=False, image=None, skip_cellbin=True,
                            create_gem=False, read_matrix='tissue', bin_size=1) -> 'sctidy_dict':
    """Plan one SAW 8.3 ``saw count`` transcriptomics run (no files are written).

    All inputs are explicit; nothing is globbed or inferred. ``saw`` is the SAW
    executable (resolved on PATH at execution; ``saw --version`` must report
    8.3.x). ``sample_id`` becomes ``--id`` and the run folder
    ``output_dir/<sample_id>``; ``chip_sn`` (``--sn``) must equal the chip-mask
    filename stem (``<chip_sn>.barcodeToPos.h5``).

    ``fastq_r1``/``fastq_r2`` are equal-length lists of paired files named
    ``<stem>_1.fq.gz``/``<stem>_2.fq.gz`` (or ``_R1``/``_R2``). SAW 8.3 only
    accepts FASTQ *folders* (``--fastqs``) and scans them itself, so execution
    stages symlinks with exactly these names into ``output_dir/fastqs`` (the
    only folder passed) and afterwards checks that SAW's recorded
    ``pipeline-logs/config.yaml`` lists exactly the staged R1/R2 files.

    ``kit_version`` (e.g. ``'Stereo-seq T FF V1.2'``) and ``sequencing_type``
    (e.g. ``'PE100_50+100'``) are required, as in the SAW CLI. ``organism``,
    ``tissue`` and ``reference`` (a SAW ``makeRef`` folder containing
    ``STAR/Genome``) are required here.

    ``n_jobs`` resolves as in ``resolve_fastq_resources`` and
    becomes ``--threads-num`` (Snakemake cores). ``memory_gb`` becomes
    ``--memory``: SAW passes it to Snakemake as a scheduling pool
    (``--resources mem_gb``), not an RSS limit, and aborts when a job declares
    more. It must be at least ``SAW_MIN_MEMORY_GB`` (70, the SAW 8.3.0
    annotation declaration), so the auto tiers (at most 56 GB) are refused and
    an explicit ``memory_gb`` is needed.

    ``no_bam=False`` keeps SAW's annotated BAM (project BAM-retention policy);
    ``no_bam=True`` is an explicit storage opt-out. ``create_gem=False`` by
    default because GEF is SAW's native matrix; ``create_gem=True`` adds
    ``--create-gem`` and the GEM is checked against the GEF. Without ``image``
    cell segmentation cannot run, so ``skip_cellbin`` must stay True.
    ``read_matrix`` selects ``<chip_sn>.tissue.gef`` (default) or
    ``<chip_sn>.raw.gef``, read at ``bin_size`` by ``read_stereoseq``.

    Parameters
    ----------
    sample_id : required
        ``--id`` and run folder ``<output_dir>/<sample_id>``; letters, digits, underscore, hyphen;
        not ``'fastqs'`` or ``'logs'``.
    output_dir : required
        Output root (``--output``); must not already exist.
    saw : required
        SAW executable name or path; resolved on ``PATH`` at execution.
    chip_sn : required
        Chip serial (``--sn``); must equal the chip-mask filename stem.
    chip_mask : required
        Existing chip mask ``.h5`` file (``<chip_sn>.barcodeToPos.h5``).
    fastq_r1 : required
        Non-empty list/tuple of existing R1 files named ``<stem>_1.fq.gz`` or ``<stem>_R1.fq.gz``.
    fastq_r2 : required
        List/tuple of R2 files of the same length, paired with ``fastq_r1`` by stem
        (``<stem>_2.fq.gz`` or ``<stem>_R2.fq.gz``); basenames must be distinct.
    kit_version : required
        ``--kit-version`` string, e.g. ``'Stereo-seq T FF V1.2'``.
    sequencing_type : required
        ``--sequencing-type`` string, e.g. ``'PE100_50+100'``.
    organism : required
        ``--organism`` token (letters, digits, ``_``, ``.``, ``-``).
    tissue : required
        ``--tissue`` token (letters, digits, ``_``, ``.``, ``-``).
    reference : required
        SAW ``makeRef`` folder containing ``STAR/Genome`` (``--reference``).
    n_jobs : default None
        ``--threads-num``; resolved like ``n_jobs`` in ``resolve_fastq_resources``.
    memory_gb : default None
        ``--memory`` (Snakemake ``mem_gb`` pool, not an RSS limit); must resolve to at least 70
        (``SAW_MIN_MEMORY_GB``), so an explicit value is needed.
    total_memory_gb : default None
        Physical RAM override for auto resource mode.
    rrna_remove : default False
        Bool; adds ``--rRNA-remove``.
    uniquely_mapped_only : default False
        Bool; adds ``--uniquely-mapped-only``.
    no_bam : default False
        Bool; ``True`` adds ``--no-bam`` (explicit opt-out of keeping the annotated BAM).
    image : default None
        Optional existing ``.tif``/``.tiff`` image (``--image``).
    skip_cellbin : default True
        Bool; adds ``--skip-cellbin``. Must stay ``True`` when ``image`` is ``None``.
    create_gem : default False
        Bool; adds ``--create-gem``; the GEM is then checked against the GEF at execution.
    read_matrix : default 'tissue'
        GEF read after the run: ``'tissue'`` (``<chip_sn>.tissue.gef``) or ``'raw'``
        (``<chip_sn>.raw.gef``).
    bin_size : default 1
        Positive integer bin size (lattice steps) used by ``read_stereoseq`` at validation.

    Returns
    -------
    ``dict`` plan with keys ``backend`` (``'saw_8.3_count'``), ``sample_id``, ``output_dir``,
    ``chip_sn``, ``chip_mask``, ``fastq_r1``, ``fastq_r2``, ``fastq_stage_dir``,
    ``staged_fastq_r1``, ``staged_fastq_r2``, ``kit_version``, ``sequencing_type``, ``organism``,
    ``tissue``, ``reference``, ``n_jobs``, ``memory_gb``, ``resources``, ``rrna_remove``,
    ``uniquely_mapped_only``, ``no_bam``, ``create_bam``, ``image``, ``skip_cellbin``,
    ``create_gem``, ``read_matrix``, ``bin_size``, ``tools``, ``run_dir``, ``outs_dir``,
    ``native_gef``, ``gem_path``, ``bam_dir``, ``saw_config`` and ``steps``.

    Examples
    --------
    >>> from sctidy.fastq.spatial_fastq import plan_stereoseq_workflow
    >>> plan = plan_stereoseq_workflow('S1', 'saw_runs/', saw='saw', chip_sn='C04042E3', chip_mask='C04042E3.barcodeToPos.h5',
    ...     fastq_r1=['lane1_1.fq.gz'], fastq_r2=['lane1_2.fq.gz'], kit_version='Stereo-seq T FF V1.2',
    ...     sequencing_type='PE100_50+100', organism='Mouse', tissue='Brain', reference='saw_reference/mouse', memory_gb=128)
    """
    _id(sample_id, 'sample_id')
    if sample_id in ('fastqs', 'logs'): raise ValueError('sample_id must not be "fastqs" or "logs" (reserved folders)')
    chip_sn = _id(chip_sn, 'chip_sn')
    kit_version = _saw_text(kit_version, 'kit_version', _SAW_KIT)
    sequencing_type = _saw_text(sequencing_type, 'sequencing_type', _SAW_SEQ)
    organism = _saw_text(organism, 'organism', _SAW_TOKEN)
    tissue = _saw_text(tissue, 'tissue', _SAW_TOKEN)
    for name, value in (('rrna_remove', rrna_remove), ('uniquely_mapped_only', uniquely_mapped_only),
                        ('no_bam', no_bam), ('skip_cellbin', skip_cellbin), ('create_gem', create_gem)):
        if type(value) is not bool: raise ValueError(f'{name} must be bool')
    if read_matrix not in SAW_READ_MATRICES: raise ValueError(f'read_matrix must be one of {SAW_READ_MATRICES}')
    if type(bin_size) is not int or bin_size < 1: raise ValueError('bin_size must be a positive integer')
    if not isinstance(saw, (str, os.PathLike)) or not str(saw): raise ValueError('saw must be an executable name or path')
    saw = str(saw)
    if not _SAW_PATH.fullmatch(saw): raise ValueError('saw executable path contains unsupported characters')
    ref = Path(reference).resolve()
    if not (ref / 'STAR' / 'Genome').is_file(): raise FileNotFoundError(ref / 'STAR' / 'Genome')
    index_bytes = sum((ref / 'STAR' / n).stat().st_size for n in ('Genome', 'SA', 'SAindex') if (ref / 'STAR' / n).is_file())
    resources = _resources(n_jobs, memory_gb, total_memory_gb, index_bytes, name='n_jobs')
    n_jobs, memory_gb = resources['n_jobs'], resources['memory_gb']
    if memory_gb < SAW_MIN_MEMORY_GB:
        raise ValueError(f'SAW 8.3 needs --memory >= {SAW_MIN_MEMORY_GB} GB (Snakemake mem_gb pool; the annotation '
                         f'rule declares 70); resolved memory_gb={memory_gb}. Pass an explicit memory_gb.')
    resources = dict(resources, create_bam=not no_bam)
    mask = _file(chip_mask, 'chip_mask', {'.h5'})
    if mask.name.split('.')[0] != chip_sn:
        raise ValueError(f'chip_sn {chip_sn!r} does not match chip mask file {mask.name!r}')
    if image is None:
        if not skip_cellbin: raise ValueError('skip_cellbin=False requires image (cell segmentation needs an image)')
    else:
        image = _saw_path(_file(image, 'image', {'.tif', '.tiff'}), 'image')
    out = Path(output_dir).resolve()
    if out.exists() or out.is_symlink(): raise FileExistsError(out)
    stage = out / 'fastqs'
    for name, path in (('chip_mask', mask), ('reference', ref), ('output_dir', out)):
        _saw_path(path, name)
    r1, r2, s1, s2 = _saw_fastqs(fastq_r1, fastq_r2, stage)
    run_dir = out / sample_id; feature = run_dir / 'outs' / 'feature_expression'
    argv = [saw, 'count', f'--id={sample_id}', f'--sn={chip_sn}', '--omics=transcriptomics',
            f'--kit-version={kit_version}', f'--sequencing-type={sequencing_type}', f'--chip-mask={mask}',
            f'--organism={organism}', f'--tissue={tissue}', f'--reference={ref}', f'--fastqs={stage}',
            f'--output={out}', f'--threads-num={n_jobs}', f'--memory={memory_gb}']
    argv += [flag for flag, on in (('--rRNA-remove', rrna_remove), ('--uniquely-mapped-only', uniquely_mapped_only),
                                   ('--no-bam', no_bam), ('--create-gem', create_gem),
                                   ('--skip-cellbin', skip_cellbin)) if on]
    if image is not None: argv.append(f'--image={image}')
    gef = feature / f'{chip_sn}.{read_matrix}.gef'
    return dict(backend='saw_8.3_count', sample_id=sample_id, output_dir=str(out), chip_sn=chip_sn,
                chip_mask=str(mask), fastq_r1=r1, fastq_r2=r2, fastq_stage_dir=str(stage),
                staged_fastq_r1=s1, staged_fastq_r2=s2, kit_version=kit_version,
                sequencing_type=sequencing_type, organism=organism, tissue=tissue, reference=str(ref),
                n_jobs=n_jobs, memory_gb=memory_gb, resources=resources, rrna_remove=rrna_remove,
                uniquely_mapped_only=uniquely_mapped_only, no_bam=no_bam, create_bam=not no_bam,
                image=image, skip_cellbin=skip_cellbin, create_gem=create_gem, read_matrix=read_matrix,
                bin_size=bin_size, tools={'saw': saw}, run_dir=str(run_dir), outs_dir=str(run_dir / 'outs'),
                native_gef=str(gef),
                gem_path=str(feature / f'{chip_sn}.{read_matrix}.gem.gz') if create_gem else None,
                bam_dir=None if no_bam else str(run_dir / 'outs' / 'bam' / 'annotated_bam'),
                saw_config=str(run_dir / 'pipeline-logs' / 'config.yaml'),
                steps=[dict(stage='saw_count', argv=argv, cwd=str(out))])


_SAW_PLAN_KEYS = ('sample_id', 'output_dir', 'chip_sn', 'chip_mask', 'fastq_r1', 'fastq_r2', 'kit_version',
                  'sequencing_type', 'organism', 'tissue', 'reference', 'n_jobs', 'memory_gb', 'rrna_remove',
                  'uniquely_mapped_only', 'no_bam', 'image', 'skip_cellbin', 'create_gem', 'read_matrix', 'bin_size')


def _saw_config_inputs(path):
    """Read SAW_VERSION and fq1/fq2 from SAW's pipeline-logs/config.yaml.

    Only the plain block-list layout SAW writes is parsed; FASTQ paths are
    restricted to characters YAML emits unquoted and unwrapped.
    """
    found, key, section = {'fq1': None, 'fq2': None, 'SAW_VERSION': None}, None, None
    for line in Path(path).read_text().splitlines():
        if line and not line.startswith(' '):
            section, key = line.rstrip(':'), None; continue
        if section != 'inputs': continue
        if line.startswith('  - ') and key in ('fq1', 'fq2'):
            found[key].append(line[4:].strip()); continue
        m = re.fullmatch(r'  ([A-Za-z0-9_]+):(?: (.*))?', line)
        if m:
            key = m[1]
            if key in ('fq1', 'fq2') and found[key] is None: found[key] = []
            elif key == 'SAW_VERSION': found[key] = (m[2] or '').strip().strip("'\"")
            continue
        if not line.startswith('    '): key = None
    return found


def _same_square_bins(a, b):
    """True when two read_stereoseq results carry identical counts, axes and coordinates."""
    import numpy as np
    return (a.shape == b.shape and a.X.dtype == b.X.dtype and (a.X != b.X).nnz == 0
            and a.obs_names.equals(b.obs_names) and a.var_names.equals(b.var_names)
            and list(a.var['gene_name']) == list(b.var['gene_name'])
            and np.array_equal(a.obsm['spatial'], b.obsm['spatial']))


@sctidy_io
@single_threaded
def execute_stereoseq_workflow(plan, *, run=False, return_result=False):
    """Execute a ``plan_stereoseq_workflow`` plan with SAW 8.3 and validate its output.

    ``run=False`` returns the plan unchanged. With ``run=True`` the plan is
    rebuilt canonically and must match; ``saw --version`` must report 8.3.x and
    ``saw count -h`` must list every planned flag. FASTQ symlinks are staged,
    ``saw count`` runs with ``shell=False`` (cwd ``output_dir``, log
    ``output_dir/logs/<sample_id>_saw_count.log``) and a minimal allowlisted
    environment. SAW copies its environment into ``pipeline-logs/stereo_log``;
    once SAW exits (success or failure) every ``[environ] NAME=value`` line there
    keeps its NAME but its value is redacted, and the counts are recorded under
    ``log_redaction``. Afterwards SAW's recorded FASTQ lists and
    version are checked, the chosen GEF is read with ``read_stereoseq`` at the
    planned ``bin_size`` (and the GEM, if created, must give the identical
    AnnData), BAM presence is checked unless ``no_bam``, and
    ``verified_output`` (n_obs, n_vars, total_counts) and ``status='validated'``
    are recorded. ``return_result=True`` adds the AnnData under ``result``.
    Native outputs and logs are retained on failure.

    Parameters
    ----------
    plan : required
        Plan ``dict`` from ``plan_stereoseq_workflow``.
    run : default False
        Bool; ``False`` returns the plan unchanged.
    return_result : default False
        Bool; ``True`` adds the validated ``AnnData`` under the ``result`` key.

    Returns
    -------
    ``sctidy_dict``: with ``run=False``, the input plan; with ``run=True``, a copy with ``log``,
    ``saw_version``, ``steps[0]['returncode']``, ``log_redaction``, ``verified_output`` (``n_obs``,
    ``n_vars``, ``total_counts``), ``status='validated'`` and, if requested, ``result``.

    Examples
    --------
    >>> from sctidy.fastq.spatial_fastq import plan_stereoseq_workflow, execute_stereoseq_workflow
    >>> plan = plan_stereoseq_workflow('S1', 'saw_runs/', saw='saw', chip_sn='C04042E3', chip_mask='C04042E3.barcodeToPos.h5',
    ...     fastq_r1=['lane1_1.fq.gz'], fastq_r2=['lane1_2.fq.gz'], kit_version='Stereo-seq T FF V1.2',
    ...     sequencing_type='PE100_50+100', organism='Mouse', tissue='Brain', reference='saw_reference/mouse', memory_gb=128)
    >>> result = execute_stereoseq_workflow(plan, run=True, return_result=True)
    """
    if type(return_result) is not bool: raise ValueError('return_result must be bool')
    if type(run) is not bool: raise ValueError('run must be bool')
    if not run: return plan
    if not isinstance(plan, dict) or plan.get('backend') != 'saw_8.3_count':
        raise ValueError('plan is not a SAW 8.3 plan from plan_stereoseq_workflow')
    _reject_renamed_plan_fields(plan, 'plan_stereoseq_workflow')
    try:
        canonical = plan_stereoseq_workflow(**{k: plan[k] for k in _SAW_PLAN_KEYS},
                                            saw=plan['tools']['saw'])
    except KeyError as exc:
        raise ValueError(f'workflow plan does not match canonical plan (missing {exc})') from None
    if not _resources_match(plan) or {k: v for k, v in plan.items() if k != 'resources'} != {
            k: v for k, v in canonical.items() if k != 'resources'}:
        raise ValueError('workflow plan does not match canonical plan')
    exe = shutil.which(plan['tools']['saw'])
    if not exe: raise FileNotFoundError(f"required executable not found: {plan['tools']['saw']}")
    exe = _saw_path(Path(exe).resolve(), 'saw executable')
    env = _vendor_env.vendor_env()
    version = subprocess.run([exe, '--version'], capture_output=True, text=True, shell=False, timeout=60, env=env)
    match = re.search(r'\bSAW\s+v?(\d+)\.(\d+)\.(\d+)', version.stdout + version.stderr)
    if version.returncode or not match or (int(match[1]), int(match[2])) != SAW_VERSION_SERIES:
        raise RuntimeError('requires SAW 8.3.x (8.3.0 validated); other versions are unvalidated')
    saw_version = '.'.join(match.groups())
    help_result = subprocess.run([exe, 'count', '-h'], capture_output=True, text=True, shell=False, timeout=60, env=env)
    for flag in (x.split('=', 1)[0] for x in plan['steps'][0]['argv'] if x.startswith('--')):
        if help_result.returncode or flag not in help_result.stdout + help_result.stderr:
            raise RuntimeError(f'SAW count CLI lacks required flag {flag}')
    out = Path(plan['output_dir']); out.mkdir(parents=True, exist_ok=False)
    stage = Path(plan['fastq_stage_dir']); stage.mkdir()
    for src, dst in zip(plan['fastq_r1'] + plan['fastq_r2'], plan['staged_fastq_r1'] + plan['staged_fastq_r2']):
        Path(dst).symlink_to(Path(src).resolve())
    log = out / 'logs' / f"{plan['sample_id']}_saw_count.log"; log.parent.mkdir()
    argv = list(plan['steps'][0]['argv']); argv[0] = exe
    done = deepcopy(plan); done['log'] = str(log); done['saw_version'] = saw_version
    with log.open('x') as stream:
        stream.write('$ ' + ' '.join(argv) + '\n'); stream.flush()
        try:
            result = subprocess.run(argv, cwd=out, stdout=stream, stderr=subprocess.STDOUT, shell=False, env=env)
        finally:
            # SAW 8.3 copies its whole environment into stereo_log as [environ] NAME=value lines.
            redaction = [_vendor_env.redact_environ_log(Path(plan['run_dir']) / 'pipeline-logs' / 'stereo_log')]
    done['steps'][0]['returncode'] = result.returncode
    done['log_redaction'] = redaction
    if result.returncode:
        raise RuntimeError(f'SAW count failed (exit {result.returncode}); outputs retained; environment values '
                           f'redacted in {_vendor_env.total_redacted(redaction)} stereo_log lines; see {log}')
    try:
        recorded = _saw_config_inputs(plan['saw_config'])
        if recorded['SAW_VERSION'] != saw_version:
            raise ValueError(f"SAW config records version {recorded['SAW_VERSION']!r}, expected {saw_version!r}")
        if (sorted(recorded['fq1'] or []) != sorted(plan['staged_fastq_r1'])
                or sorted(recorded['fq2'] or []) != sorted(plan['staged_fastq_r2'])):
            raise ValueError('SAW recorded FASTQ lists differ from the staged R1/R2 files')
        gef = Path(plan['native_gef'])
        if not gef.is_file() or gef.stat().st_size == 0: raise ValueError(f'GEF missing or empty: {gef}')
        native = read_stereoseq(gef, sample_id=plan['sample_id'], bin_size=plan['bin_size'])
        if native.n_obs == 0 or native.n_vars == 0: raise ValueError('empty count axes')
        if plan['create_gem']:
            gem = Path(plan['gem_path'])
            if not gem.is_file() or gem.stat().st_size == 0: raise ValueError(f'GEM missing or empty: {gem}')
            if not _same_square_bins(native, read_stereoseq(gem, sample_id=plan['sample_id'], bin_size=plan['bin_size'])):
                raise ValueError('GEM and GEF give different count matrices')
        if not plan['no_bam'] and not any(Path(plan['bam_dir']).glob('*.bam')):
            raise ValueError(f"annotated BAM missing in {plan['bam_dir']}")
    except Exception as exc:
        with log.open('a') as stream: stream.write(f'\nOutput validation failed: {exc}\n')
        raise RuntimeError(f'SAW output validation failed: {exc}; outputs retained; see {log}') from exc
    done['verified_output'] = {'n_obs': native.n_obs, 'n_vars': native.n_vars,
                               'total_counts': int(native.X.sum(dtype='int64'))}
    done['status'] = 'validated'
    if return_result: done['result'] = native
    return done


@sctidy_io
@single_threaded
def run_stereoseq_workflow(*args, run=False, return_result=False, **kwargs) -> 'sctidy_dict':
    """``plan_stereoseq_workflow`` followed by ``execute_stereoseq_workflow``.

    Parameters
    ----------
    *args
        Positional arguments forwarded to ``plan_stereoseq_workflow``.
    run : default False
        As in ``execute_stereoseq_workflow``.
    return_result : default False
        As in ``execute_stereoseq_workflow``.
    **kwargs
        Keyword arguments forwarded to ``plan_stereoseq_workflow``.

    Returns
    -------
    as ``execute_stereoseq_workflow``.

    Examples
    --------
    >>> from sctidy.fastq.spatial_fastq import run_stereoseq_workflow
    >>> result = run_stereoseq_workflow('S1', 'saw_runs/', saw='saw', chip_sn='C04042E3', chip_mask='C04042E3.barcodeToPos.h5',
    ...     fastq_r1=['lane1_1.fq.gz'], fastq_r2=['lane1_2.fq.gz'], kit_version='Stereo-seq T FF V1.2',
    ...     sequencing_type='PE100_50+100', organism='Mouse', tissue='Brain', reference='saw_reference/mouse', memory_gb=128, run=True, return_result=True)
    """
    return execute_stereoseq_workflow(plan_stereoseq_workflow(*args, **kwargs), run=run, return_result=return_result)


@sctidy_io
@single_threaded
def import_stereoseq_result(path, *, sample_id, bin_size, **kwargs) -> 'sctidy_object':
    """Read an explicitly named SAW GEF (square-bin ``geneExp``) or GEM file.

    The path is never inferred from a SAW output folder; ``kwargs`` are passed
    to ``read_stereoseq``.

    Parameters
    ----------
    path : required
        GEF or GEM[.gz] file path.
    sample_id : required
        Sample name passed to ``read_stereoseq``.
    bin_size : required
        Positive integer bin size in lattice steps.
    **kwargs
        Forwarded to ``read_stereoseq`` (``library_id``, ``lattice_pitch``, ``lattice_pitch_unit``,
        ``origin``, ``y_direction``).

    Returns
    -------
    ``sctidy_object`` as returned by ``read_stereoseq``.

    Examples
    --------
    >>> from sctidy.fastq.spatial_fastq import import_stereoseq_result
    >>> adata = import_stereoseq_result('C04042E3.tissue.gef', sample_id='S1', bin_size=50)
    """
    return read_stereoseq(path, sample_id=sample_id, bin_size=bin_size, **kwargs)
