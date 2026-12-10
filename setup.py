"""Build the private, unmodified Annoy 1.17.3 extensions (no external Annoy).

Two builds of the same sources: ``sctidy._vendor.scrublet._annoy`` with upstream
Annoy's flags (Scrublet), and ``sctidy._vendor.annoy_seurat`` with the flags of
RcppAnnoy as Seurat uses it: no AVX code path, no FMA contraction, no fast-math and
single-threaded tree building, so ``FindNeighbors(nn.method='annoy')`` neighbours
are reproduced exactly.
"""
import os
import platform

from setuptools import Extension, setup

# Match upstream Annoy 1.17.3 defaults, including its floating-point flags.
compile_args = ['-D_CRT_SECURE_NO_WARNINGS', '-fpermissive']
link_args = []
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
    compile_args = os.environ['ANNOY_COMPILER_ARGS'].split(',')
if os.environ.get('ANNOY_LINKER_ARGS'):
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
setup(ext_modules=[
    Extension('sctidy._vendor.scrublet._annoy.annoylib', [base + 'annoymodule.cc'],
              depends=depends, extra_compile_args=compile_args, extra_link_args=link_args),
    Extension('sctidy._vendor.annoy_seurat.annoylib',
              ['sctidy/_vendor/annoy_seurat/annoymodule_seurat.cc'],
              depends=depends, extra_compile_args=seurat_args, extra_link_args=seurat_link),
])
