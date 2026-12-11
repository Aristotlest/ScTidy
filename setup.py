"""Build the private, unmodified Annoy 1.17.3 extensions (no external Annoy).

Two builds of the same sources: ``sctidy._vendor.scrublet._annoy`` (Scrublet) and
``sctidy._vendor.annoy_seurat`` with the flags of RcppAnnoy as Seurat uses it: no AVX
code path, no FMA contraction, no fast-math and single-threaded tree building, so
``FindNeighbors(nn.method='annoy')`` neighbours are reproduced exactly.

The Scrublet build keeps upstream Annoy's optimisation flags but not its
``-march=native``: a binary built for the build machine's CPU fails on CPUs without
the same instruction set extensions (e.g. AVX-512), and Annoy's distance sums, and
hence its approximate neighbours, differ between its scalar, AVX and AVX-512 code
paths. The default (``portable``) build uses the baseline instruction set of the
target architecture, so a wheel runs on every CPU of that architecture and gives the
same neighbours on all of them. ``SCTIDY_ANNOY_NATIVE=1`` restores upstream's
``-march=native`` (``native``) for a local source build, e.g. to compare with an
upstream ``annoy`` compiled on the same machine; ``ANNOY_COMPILER_ARGS`` replaces the
flags entirely (``custom``). The variant is written to ``annoy_build.json`` beside the
extension and recorded in the Scrublet audit.
"""
import json
import os
import platform
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

# Upstream Annoy 1.17.3 defaults, including its floating-point flags, without -march/-mcpu=native.
compile_args = ['-D_CRT_SECURE_NO_WARNINGS', '-fpermissive']
link_args = []
variant = 'portable'
if os.environ.get('SCTIDY_ANNOY_NATIVE') == '1':
    variant = 'native'
    if platform.machine() == 'ppc64le':
        compile_args += ['-mcpu=native']
    if platform.machine() == 'x86_64' and platform.system() != 'Darwin':
        compile_args += ['-march=native']
if os.name != 'nt':
    compile_args += ['-O3', '-ffast-math', '-fno-associative-math']
compile_args += ['-DANNOYLIB_MULTITHREADED_BUILD']
if os.name != 'nt':
    compile_args += ['-std=c++14']
if platform.system() == 'Darwin':
    compile_args += ['-mmacosx-version-min=10.12']
    link_args += ['-stdlib=libc++', '-mmacosx-version-min=10.12']
if os.environ.get('ANNOY_COMPILER_ARGS'):
    variant = 'custom'
    compile_args = os.environ['ANNOY_COMPILER_ARGS'].split(',')
if os.environ.get('ANNOY_LINKER_ARGS'):
    variant = 'custom'
    link_args = os.environ['ANNOY_LINKER_ARGS'].split(',')
base = 'sctidy/_vendor/scrublet/_annoy/'
depends = [base + name for name in ('annoylib.h', 'kissrandom.h', 'mman.h')]
# RcppAnnoy-equivalent build (fixed; not affected by ANNOY_COMPILER_ARGS).
seurat_args = ['-D_CRT_SECURE_NO_WARNINGS', '-DNO_MANUAL_VECTORIZATION']
if os.name != 'nt':
    seurat_args += ['-fpermissive', '-O2', '-ffp-contract=off', '-fno-fast-math', '-std=c++14']
seurat_link = ['-stdlib=libc++', '-mmacosx-version-min=10.12'] if platform.system() == 'Darwin' else []
if platform.system() == 'Darwin':
    seurat_args += ['-mmacosx-version-min=10.12']
SCRUBLET_ANNOY = 'sctidy._vendor.scrublet._annoy.annoylib'
BUILD_RECORD = 'annoy_build.json'


class build_ext_with_record(build_ext):
    """Write the Scrublet Annoy build variant and flags beside the built extension."""

    def run(self):
        super().run()
        target = Path(self.get_ext_fullpath(SCRUBLET_ANNOY)).parent / BUILD_RECORD
        target.parent.mkdir(parents=True, exist_ok=True)
        record = {'variant': variant, 'machine': platform.machine(),
                  'compile_args': compile_args, 'link_args': link_args}
        target.write_text(json.dumps(record, indent=1) + '\n', encoding='utf-8')


setup(cmdclass={'build_ext': build_ext_with_record}, ext_modules=[
    Extension(SCRUBLET_ANNOY, [base + 'annoymodule.cc'],
              depends=depends, extra_compile_args=compile_args, extra_link_args=link_args),
    Extension('sctidy._vendor.annoy_seurat.annoylib',
              ['sctidy/_vendor/annoy_seurat/annoymodule_seurat.cc'],
              depends=depends, extra_compile_args=seurat_args, extra_link_args=seurat_link),
])
