# SPDX-License-Identifier: GPL-3.0-or-later
"""Launch one route process and record external wall time, exit status and max RSS (os.wait4 rusage of the child;
substitute for /usr/bin/time -v, which is not installed). No environment values are written.

usage: python -I -B run_one.py ROUTE(R|Py) DATA_DIR OUT_DIR SEED EXT_JSON LOG PYTHON RSCRIPT R_SCRIPTS_DIR
PYTHON / RSCRIPT = interpreters for the two routes; R_SCRIPTS_DIR is passed on to scaling_r.R.
"""
import sys, os, json, time, subprocess
from pathlib import Path

S = str(Path(__file__).resolve().parent)  # this directory (scaling_r.R, scaling_py.py)
THREAD_VARS = ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'RCPP_PARALLEL_NUM_THREADS',
               'NUMBA_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'R_DATATABLE_NUM_THREADS']


def main(route, data, out, seed, ext, log, PY, RS, RSCRIPTS):
    env = dict(os.environ)
    env.update({k: '1' for k in THREAD_VARS}); env['MPLBACKEND'] = 'Agg'
    launch = time.time()
    if route == 'R':
        cmd = [RS, '--vanilla', f'{S}/scaling_r.R', data, out, seed, f'{launch:.6f}', RSCRIPTS]
    else:
        cmd = [PY, '-I', '-B', f'{S}/scaling_py.py', data, out, seed, f'{launch:.6f}']
    with open(log, 'x') as lf:
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd='/tmp')
        _, status, ru = os.wait4(p.pid, 0)
    wall = time.time() - launch
    rec = dict(route=route, data_dir=data, out_dir=out, seed=int(seed), cmd=cmd[:3],
               exit_code=os.waitstatus_to_exitcode(status), wall_s=round(wall, 2),
               child_maxrss_gib=round(ru.ru_maxrss / 1024 ** 2, 3), child_user_s=round(ru.ru_utime, 1),
               child_sys_s=round(ru.ru_stime, 1), thread_vars_set_to_1=THREAD_VARS,
               started=time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(launch)))
    with open(ext, 'x') as f:
        json.dump(rec, f, indent=1)
    print(json.dumps(rec))


if __name__ == '__main__':
    if sys.argv[1:2] in (['-h'], ['--help']) or len(sys.argv) - 1 != 9:  # usage guard (repository copy)
        print(__doc__)
        sys.exit(0 if sys.argv[1:2] in (['-h'], ['--help']) else 2)
    main(*sys.argv[1:10])
