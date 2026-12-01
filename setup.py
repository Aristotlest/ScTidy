"""Build the private, unmodified Annoy 1.17.3 extension (no external Annoy)."""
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
setup(ext_modules=[Extension(
    'sctidy._vendor.scrublet._annoy.annoylib', [base + 'annoymodule.cc'],
    depends=[base + name for name in ('annoylib.h', 'kissrandom.h', 'mman.h')],
    extra_compile_args=compile_args, extra_link_args=link_args,
)])
