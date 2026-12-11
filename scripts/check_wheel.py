"""Check a built sctidy wheel: metadata (PEP 639 licence fields, dependencies) and contents.

Usage: python scripts/check_wheel.py dist/sctidy-*.whl

Used by CI (.github/workflows/ci.yml) and for local release checks; exits
non-zero with a list of problems.  Stdlib only.
"""
from email.parser import Parser
from pathlib import Path
import sys
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def check(wheel):
    config = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))
    project = config['project']
    problems = []
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        dist_info = f"sctidy-{project['version']}.dist-info"
        metadata = Parser().parsestr(archive.read(f'{dist_info}/METADATA').decode('utf-8'))
    top = sorted({name.split('/')[0] for name in names})
    if top != ['sctidy', dist_info]:
        problems.append(f'unexpected top-level entries: {top}')
    expected = {'Name': 'sctidy', 'Version': project['version'], 'License-Expression': project['license']}
    for key, value in expected.items():
        if metadata.get(key) != value:
            problems.append(f'METADATA {key}={metadata.get(key)!r}, expected {value!r}')
    # Specifier order is not significant (setuptools may reorder them).
    specifiers = lambda text: {part.strip() for part in (text or '').split(',')}
    if specifiers(metadata.get('Requires-Python')) != specifiers(project['requires-python']):
        problems.append(f"METADATA Requires-Python={metadata.get('Requires-Python')!r}")
    licence_files = set(metadata.get_all('License-File') or [])
    for required in ('LICENSE', 'NOTICE.md'):
        if required not in licence_files:
            problems.append(f'License-File missing {required}')
    if not any(item.startswith('licenses/') for item in licence_files):
        problems.append('no licenses/** License-File entries')
    for item in licence_files:
        if f'{dist_info}/licenses/{item}' not in names:
            problems.append(f'licence file not in wheel: {item}')
    requires = metadata.get_all('Requires-Dist') or []
    core = [r for r in requires if 'extra ==' not in r]
    for dependency in project['dependencies']:
        if dependency not in core:
            problems.append(f'core Requires-Dist missing {dependency}')
    extras = set(metadata.get_all('Provides-Extra') or [])
    if extras != set(project['optional-dependencies']):
        problems.append(f'Provides-Extra {sorted(extras)} != {sorted(project["optional-dependencies"])}')
    source_modules = {p.relative_to(ROOT).as_posix() for p in (ROOT / 'sctidy').rglob('*.py')
                      if '__pycache__' not in p.parts}
    shipped_modules = {n for n in names if n.endswith('.py')}
    if source_modules - shipped_modules:
        problems.append(f'modules missing from wheel: {sorted(source_modules - shipped_modules)}')
    for required in ('sctidy/__init__.py', 'sctidy/R/read_r_object.R', 'sctidy/R/read_seurat_object.R',
                     'sctidy/R/probe_r_object.R',
                     'sctidy/_vendor/rctd/likelihood.npz', 'sctidy/_vendor/limma/MANIFEST.json'):
        if required not in names:
            problems.append(f'missing {required}')
    if not any(n.startswith('sctidy/_vendor/scrublet/_annoy/annoylib') and n.endswith('.so') for n in names):
        problems.append('compiled Annoy extension (annoylib*.so) missing')
    # A distributed wheel must not be tied to the build machine's CPU (setup.py, SCTIDY_ANNOY_NATIVE).
    build_record = 'sctidy/_vendor/scrublet/_annoy/annoy_build.json'
    if build_record not in names:
        problems.append(f'missing {build_record}')
    else:
        import json
        with zipfile.ZipFile(wheel) as archive:
            variant = json.loads(archive.read(build_record)).get('variant')
        if variant != 'portable':
            problems.append(f'Scrublet Annoy build variant is {variant!r}, expected portable')
    summary = dict(files=len(names), python_modules=len(shipped_modules),
                   license_files=len(licence_files), core_requires=len(core), extras=sorted(extras))
    return problems, summary


def main(argv):
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    problems, summary = check(argv[0])
    print('wheel summary:', summary)
    for problem in problems:
        print('PROBLEM:', problem)
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
