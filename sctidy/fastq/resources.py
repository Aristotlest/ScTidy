"""Dependency-free FASTQ planning budgets; these are not hard RSS limits."""
import math
import numbers
import os
from pathlib import Path
import subprocess
import sys
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io

__all__ = ['resolve_fastq_resources', 'MIN_FASTQ_TOTAL_MEMORY_GB', 'FASTQ_TIER_64_MIN_GB',
           'FASTQ_TIER_BUDGET_CAP_GB', 'MIN_FASTQ_MEMORY_BUDGET_GB']

# GiB. 28 GiB is what a nominal 32 GB host reports; tested: 32 GB is the
# practical minimum for upstream FASTQ processing.
MIN_FASTQ_TOTAL_MEMORY_GB = 28.0
# GiB of detected RAM from which the 64 GB tier (the auto-mode ceiling) applies.
FASTQ_TIER_64_MIN_GB = 56.0
# Auto-mode memory_gb ceiling per tier (GiB); explicit memory_gb is not capped.
FASTQ_TIER_BUDGET_CAP_GB = {32: 24, 64: 56}
# Smallest explicit memory_gb budget accepted in manual mode (GiB).
MIN_FASTQ_MEMORY_BUDGET_GB = 20
_TIER_RESERVE_GB = 8.0
_GUIDANCE = ('Run FASTQ upstream on a larger machine or server and import the count matrices '
             'here, pass total_memory_gb if detection is wrong, or pass an explicit memory_gb '
             f'(>= {MIN_FASTQ_MEMORY_BUDGET_GB}) to plan within a cgroup/scheduler limit.')


# Plan/record fields renamed to ``n_jobs`` on 2026-12-01 (no aliases are kept).
_RENAMED_PLAN_FIELDS = ('cores', 'threads')


def _reject_renamed_plan_fields(plan, planner):
    """Raise a clear error for a plan written before the ``n_jobs`` rename.

    Without this check such a plan fails with ``KeyError: 'n_jobs'``. Non-dict
    plans are left to the caller's own validation.
    """
    if not isinstance(plan, dict):
        return
    resources = plan.get('resources')
    found = [key for key in _RENAMED_PLAN_FIELDS
             if key in plan or (isinstance(resources, dict) and key in resources)]
    if found:
        raise ValueError(
            f"plan records {found[0]!r}, which was renamed to 'n_jobs' (2026-12-01); the plan was "
            f"created by an older scTidy and cannot be replayed. Re-create it with {planner}(...) "
            f"using the same inputs (n_jobs takes the former {found[0]!r} value).")


def _positive(value, name, *, integer=False):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f'{name} must be a positive finite ' + ('integer' if integer else 'number'))
    if not math.isfinite(value) or value <= 0 or (integer and not isinstance(value, numbers.Integral)):
        raise ValueError(f'{name} must be a positive finite ' + ('integer' if integer else 'number'))
    return int(value) if integer else float(value)


def _physical_memory_gb():
    """Read physical (not currently free) memory without optional dependencies."""
    if sys.platform.startswith('linux'):
        try:
            for line in Path('/proc/meminfo').read_text().splitlines():
                fields = line.split()
                if fields and fields[0] == 'MemTotal:' and len(fields) == 3 and fields[2] == 'kB':
                    return int(fields[1]) * 1024 / 1024**3
        except (OSError, ValueError):
            pass
    elif sys.platform == 'darwin':
        try:
            return int(subprocess.check_output(['/usr/sbin/sysctl', '-n', 'hw.memsize'], text=True)) / 1024**3
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    elif sys.platform == 'win32':
        import ctypes
        from ctypes import wintypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [('length', wintypes.DWORD), ('load', wintypes.DWORD)] + [
                (name, ctypes.c_ulonglong) for name in (
                    'total_phys', 'avail_phys', 'total_page', 'avail_page',
                    'total_virtual', 'avail_virtual', 'avail_extended')]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.total_phys / 1024**3
    raise RuntimeError('Cannot read physical memory; pass total_memory_gb or an explicit memory_gb budget')


def _available_cpus():
    """CPUs usable by this process (affinity mask, else CPU count), or None if unknown."""
    try:
        return len(os.sched_getaffinity(0)) or None
    except (AttributeError, OSError):
        return os.cpu_count() or None


@sctidy_io
@single_threaded
def resolve_fastq_resources(*, memory_gb=None, total_memory_gb=None, n_jobs=None,
                            bam_sort_memory_gb=None, reference_index_bytes=0):
    """Return a JSON-serializable, single-sample resource policy.

    GB here means 1024**3 bytes (GiB), MB means 1024**2 bytes. Explicit
    memory_gb selects manual mode, never probes host memory, and is rounded down
    for vendor integer-GB flags. total_memory_gb injects physical RAM in auto
    mode. Reference file sizes are a lower-bound check, not measured RSS.

    Upstream FASTQ processing needs a host with at least 32 GB RAM. Auto mode
    refuses hosts reporting less than ``MIN_FASTQ_TOTAL_MEMORY_GB`` (28 GiB)
    and has two tiers, each reserving 8 GiB: 28-<56 GiB is the 32 GB class
    (memory_gb = min(floor(total - 8), 24), n_jobs = 4) and >=56 GiB is the
    64 GB class, the auto ceiling (memory_gb = min(floor(total - 8), 56),
    n_jobs = 8). Manual mode requires memory_gb >= ``MIN_FASTQ_MEMORY_BUDGET_GB``
    (20) and applies no upper cap. When n_jobs is None, the tier default
    (manual mode: 2) is capped at the CPUs available to this process
    (affinity mask, else CPU count; the tier value is kept if neither is
    known). Explicit n_jobs are used as given.

    Parameters
    ----------
    memory_gb : default None
        Explicit memory budget in GiB; selects manual mode. Must be >= 20, has no upper cap and is
        rounded down for vendor integer-GB flags.
    total_memory_gb : default None
        Physical RAM (GiB) to use in auto mode instead of the detected value. Ignored in manual
        mode.
    n_jobs : default None
        Number of cores (positive integer), used as given. When ``None``, the tier default (manual
        mode: 2) capped at the CPUs available to the process (affinity mask, else CPU count).
    bam_sort_memory_gb : default None
        Memory (GiB) allocated to BAM sorting. When ``None``, ``min(4, memory_gb / 4)``; must be at
        most half of ``memory_gb``.
    reference_index_bytes : default 0
        Non-negative integer size of the reference index files. When non-zero, index size + BAM
        sort memory + 2 GiB workspace must stay below ``memory_gb`` (a lower-bound check, not an
        RSS guarantee).

    Returns
    -------
    ``dict`` with keys ``mode`` (``'auto'``/``'manual'``), ``total_memory_gb``,
    ``reserved_memory_gb``, ``available_memory_gb``, ``memory_gb``, ``n_jobs``, ``available_cpus``,
    ``max_concurrent_samples`` (1), ``bam_sort_memory_gb``, ``create_bam`` (always ``True``; fixed
    metadata), ``reference_index_bytes``, ``runtime_workspace_gb`` (2.0), ``policy``
    (``'single-sample-v1'``), ``tier`` and ``reason``.

    Examples
    --------
    >>> from sctidy.fastq.resources import resolve_fastq_resources
    >>> resources = resolve_fastq_resources(memory_gb=64, n_jobs=16)
    """
    if isinstance(reference_index_bytes, bool) or not isinstance(reference_index_bytes, numbers.Integral) or reference_index_bytes < 0:
        raise ValueError('reference_index_bytes must be a nonnegative integer')
    manual = memory_gb is not None
    if manual:
        cap = _positive(memory_gb, 'memory_gb')
        if cap < MIN_FASTQ_MEMORY_BUDGET_GB:
            raise ValueError(f'memory_gb={cap:g} is below the {MIN_FASTQ_MEMORY_BUDGET_GB} GB minimum '
                             'FASTQ budget; upstream processing needs a host with at least 32 GB RAM. '
                             + _GUIDANCE)
        total = None  # Do not read or substitute host memory in manual mode.
        reserved = 0.0
        available = cap
        budget = math.floor(cap)
        default_cores = 2
        tier = 'manual'
        tier_cap = None
    else:
        total = _positive(_physical_memory_gb() if total_memory_gb is None else total_memory_gb, 'total_memory_gb')
        # Nominal capacities report slightly less usable physical RAM (32 GB ~ 29-31 GiB).
        if total < MIN_FASTQ_TOTAL_MEMORY_GB:
            raise ValueError(f'FASTQ upstream processing needs a host with at least 32 GB RAM '
                             f'(detected {total:.1f} GiB; minimum {MIN_FASTQ_TOTAL_MEMORY_GB:g} GiB). '
                             + _GUIDANCE)
        if total < FASTQ_TIER_64_MIN_GB:
            tier_class, default_cores, tier = 32, 4, '32 GB class'
        else:
            tier_class, default_cores, tier = 64, 8, '64 GB class (auto ceiling)'
        reserved = _TIER_RESERVE_GB
        available = max(0.0, total - reserved)
        tier_cap = FASTQ_TIER_BUDGET_CAP_GB[tier_class]
        budget = min(math.floor(available), tier_cap)
    cpus = _available_cpus()
    tier_capped = [] if manual else (
        (['budget'] if math.floor(available) > tier_cap else [])
        + (['n_jobs'] if n_jobs is None and cpus is not None and cpus > default_cores else []))
    capped = n_jobs is None and cpus is not None and cpus < default_cores
    if n_jobs is None:
        n_jobs = min(default_cores, cpus) if cpus is not None else default_cores
    n_jobs = _positive(n_jobs, 'n_jobs', integer=True)
    sort = _positive(min(4.0, budget / 4) if bam_sort_memory_gb is None else bam_sort_memory_gb, 'bam_sort_memory_gb')
    if sort > budget / 2:
        raise ValueError('bam_sort_memory_gb must be at most half memory_gb')
    # BAM is mandatory in both resource modes.
    # Check reference + concurrent BAM sorting + a minimum runtime workspace.
    index_gb = int(reference_index_bytes) / 1024**3
    workspace = 2.0
    if reference_index_bytes and index_gb + sort + workspace >= budget:
        raise ValueError('index file sizes plus BAM sorting allocation and 2 GB workspace reach memory_gb; file size is not RSS and this budget is not a hard RAM limit')
    return dict(mode='manual' if manual else 'auto', total_memory_gb=total,
                reserved_memory_gb=reserved, available_memory_gb=available,
                memory_gb=budget, n_jobs=n_jobs, available_cpus=cpus, max_concurrent_samples=1,
                bam_sort_memory_gb=sort, create_bam=True,
                reference_index_bytes=int(reference_index_bytes), runtime_workspace_gb=workspace,
                policy='single-sample-v1', tier=tier,
                reason=('Explicit user cap; no host probe. ' if manual else 'Physical RAM minus desktop/system reserve. ') +
                       (f"Auto {' and '.join(tier_capped)} capped at the {tier_class} GB tier; "
                        'set memory_gb/n_jobs explicitly to use more. ' if tier_capped else '') +
                       (f'Default n_jobs capped at {cpus} available CPUs. ' if capped else '') +
                       'Reference size is only a lower bound; vendor/runtime RSS can exceed budgets. No queue or hard RSS enforcement.')


def _reference_bytes(reference):
    # Only inspect known STAR index metadata, never FASTQ contents.
    root = Path(reference) / 'star'
    return sum(
        (root / name).stat().st_size for name in ('Genome', 'SA', 'SAindex') if (root / name).is_file()
    )
