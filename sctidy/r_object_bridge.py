"""Read trusted R objects only: R deserialization is not a security sandbox."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


def _one(v):
    return v[0] if isinstance(v, list) and len(v) == 1 else v


def _read_csc(path):
    """Read the binary dgCMatrix written by csc_out() in read_r_object.R as a cells x features CSR.

    Layout (little-endian): int32 nrow, ncol, nnz; int32 p[ncol+1]; int32 i[nnz]; float64 x[nnz].
    The R CSC (features x cells) transposes to CSR without copying; every structural invariant
    is checked so a truncated or inconsistent file is rejected instead of silently misread.
    """
    with open(path, 'rb') as f:
        head = np.fromfile(f, dtype='<i4', count=3)
        if head.size != 3 or (head < 0).any():
            raise ValueError(f'Corrupt R matrix transfer file: {path.name}')
        nrow, ncol, nnz = (int(v) for v in head)
        p = np.fromfile(f, dtype='<i4', count=ncol + 1)
        i = np.fromfile(f, dtype='<i4', count=nnz)
        x = np.fromfile(f, dtype='<f8', count=nnz)
        extra = f.read(1)
    if p.size != ncol + 1 or i.size != nnz or x.size != nnz or extra:
        raise ValueError(f'Truncated or oversized R matrix transfer file: {path.name}')
    if p[0] != 0 or p[-1] != nnz or (np.diff(p) < 0).any() or (nnz and (i.min() < 0 or i.max() >= nrow)):
        raise ValueError(f'Inconsistent sparse structure in R matrix transfer file: {path.name}')
    m = sparse.csr_matrix((x.astype(np.float64, copy=False), i.astype(np.int32, copy=False),
                           p.astype(np.int32, copy=False)), shape=(ncol, nrow))
    if not m.has_canonical_format:
        raise ValueError(f'R matrix transfer file is not in canonical dgCMatrix order: {path.name}')
    return m


def _read_dense(path):
    """Read a float64 matrix written by dense_out() in read_r_object.R (R column-major order).

    Layout (little-endian): int32 nrow, ncol; float64 values column by column. Returns the R
    matrix as a C-contiguous (nrow, ncol) array; the size is checked exactly.
    """
    with open(path, 'rb') as f:
        head = np.fromfile(f, dtype='<i4', count=2)
        if head.size != 2 or (head < 0).any():
            raise ValueError(f'Corrupt R matrix transfer file: {path.name}')
        nrow, ncol = (int(v) for v in head)
        x = np.fromfile(f, dtype='<f8', count=nrow * ncol)
        extra = f.read(1)
    if x.size != nrow * ncol or extra:
        raise ValueError(f'Truncated or oversized R matrix transfer file: {path.name}')
    return np.ascontiguousarray(x.reshape((nrow, ncol), order='F').astype(np.float64, copy=False))


def _metadata(specs, index):
    frame = pd.DataFrame(index=pd.Index(index))
    for col in (specs or {}).values():
        name, vals, typ = _one(col['name']), [_one(v) for v in col['values']], _one(col['type'])
        if len(vals) != len(index):
            raise ValueError(f'Metadata column {name!r} has wrong length')
        if typ == 'factor':
            frame[name] = pd.Categorical(np.asarray([np.nan if v is None else str(v) for v in vals], dtype=object), categories=pd.Index(np.asarray(col['levels'],dtype=object),dtype=object), ordered=bool(_one(col['ordered'])))
        elif typ == 'integer': frame[name] = pd.array(vals, dtype='Int64')
        elif typ == 'double': frame[name] = np.asarray([np.nan if v is None else v for v in vals], dtype=float)
        elif typ == 'logical': frame[name] = pd.array(vals, dtype='boolean')
        else:
            # R character has no level semantics. Use an unordered categorical
            # so even all-missing text survives native H5AD without a global
            # nullable-string setting or write-time dtype mutation.
            frame[name] = pd.Categorical(
                [None if v is None else str(v) for v in vals], ordered=False)
    return frame


# Column renaming ('.' -> '_', Seurat cluster columns, ...) is applied by the
# readers in object_io (rename_columns=True), not here.


RSCRIPT_ENV = 'SCTIDY_RSCRIPT'


def _executable(path):
    return path is not None and os.path.isfile(path) and os.access(path, os.X_OK)


def _find_rscript(rscript=None):
    """Locate Rscript: ``rscript=`` > $SCTIDY_RSCRIPT > $R_HOME/bin/Rscript >
    Rscript next to the running Python > PATH. Explicit choices never fall back."""
    if rscript is not None:
        if not _executable(str(rscript)):
            raise RuntimeError(f'rscript={str(rscript)!r} is not an executable file')
        return str(rscript)
    configured = os.environ.get(RSCRIPT_ENV, '').strip()
    if configured:
        if not _executable(configured):
            raise RuntimeError(f'{RSCRIPT_ENV}={configured!r} is not an executable file')
        return configured
    searched = ['rscript= argument (not given)', f'${RSCRIPT_ENV} (not set)']
    r_home = os.environ.get('R_HOME', '').strip()
    if r_home:
        candidate = os.path.join(r_home, 'bin', 'Rscript')
        if _executable(candidate):
            return candidate
        searched.append(f'$R_HOME/bin/Rscript ({candidate})')
    else:
        searched.append('$R_HOME/bin/Rscript ($R_HOME not set)')
    sibling = str(Path(sys.executable).with_name('Rscript'))
    if _executable(sibling):
        return sibling
    searched.append(f'next to the Python executable ({sibling})')
    found = shutil.which('Rscript')
    if found:
        return found
    searched.append('PATH')
    raise RuntimeError('Rscript was not found; searched: ' + '; '.join(searched)
                       + f". Pass rscript=... or set {RSCRIPT_ENV}.")


def _run_r(cmd, exe, timeout, what):
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', timeout=timeout)
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f'{what} timed out after {timeout} seconds; stderr: {e.stderr!r}') from e
    except OSError as e:
        raise RuntimeError(f'Cannot execute Rscript: {exe}') from e
    if proc.returncode:
        raise RuntimeError(f'{what} failed: {proc.stderr.strip() or proc.stdout.strip()}')
    return proc.stdout


def _r_format(path, format):
    fmt = format.lower()
    if fmt == 'rda':
        fmt = 'rdata'
    if fmt == 'auto':
        fmt = {'.rds': 'rds', '.rdata': 'rdata', '.rda': 'rdata'}.get(path.suffix.lower())
        if fmt is None:
            raise ValueError(f'Cannot infer R format from suffix {path.suffix!r}')
    if fmt not in ('rds', 'rdata'):
        raise ValueError('format must be auto, rds, or rdata')
    return fmt


def _probe(path, fmt, exe, timeout):
    """Classes of the serialized objects and availability of R packages."""
    script = Path(__file__).parent / 'R' / 'probe_r_object.R'
    out = _run_r([exe, '--vanilla', str(script), str(Path(path).resolve()), fmt], exe, timeout,
                 'R object class probe')
    packages, objects = {}, {}
    for line in out.splitlines():
        parts = line.rstrip('\n').split('\t')
        if len(parts) == 3 and parts[0] == 'package':
            packages[parts[1]] = parts[2] == 'TRUE'
        elif len(parts) == 3 and parts[0] == 'object':
            objects[parts[1]] = parts[2].split('/')
    return packages, objects


def _require_packages(packages, needed, kind):
    missing = [pkg for pkg in needed if not packages.get(pkg, False)]
    if missing:
        raise RuntimeError(f'reading a {kind} object needs the R package(s) {missing} '
                           'in the library of the selected Rscript')


def _object_kind(classes):
    if 'Seurat' in classes:
        return 'Seurat'
    if 'SingleCellExperiment' in classes:
        return 'SingleCellExperiment'
    if 'matrix' in classes or 'Matrix' in classes:
        return 'matrix'
    return None


def _describe(objects):
    return '; '.join(f"{name or '<rds>'} [{'/'.join(classes)}]" for name, classes in objects.items())


def _read_r_object(path, *, format='auto', object_name=None, assay=None, orientation=None,
                   source_kind=None, rscript=None, timeout=120, seurat=None):
    """Probe the R object class, then convert it on the matching path.

    Seurat objects always use the Seurat path (``seurat`` options, defaults
    when None). SingleCellExperiment objects and matrices use the generic
    path; Seurat-only options set explicitly (``seurat['explicit']``) raise
    for them, and matrices require ``orientation``. Other classes raise.
    """
    if object_name is not None and (not isinstance(object_name, str) or not object_name.strip()):
        raise TypeError('object_name must be a nonempty string or None')
    path = Path(path)
    fmt = _r_format(path, format)
    if fmt == 'rds' and object_name is not None:
        raise ValueError('object_name applies only to RData/rda inputs')
    if path.is_dir():
        raise ValueError(f'R input path points to a directory: {path}')
    if not path.is_file():
        raise FileNotFoundError(path)
    exe = _find_rscript(rscript)
    packages, objects = _probe(path, fmt, exe, timeout)
    if not objects:
        raise ValueError('RData file is empty (no objects found)')
    if fmt == 'rds':
        name, classes = '', objects['']
    elif object_name is not None:
        if object_name not in objects:
            raise ValueError(f'Object {object_name!r} not found. Available objects: {_describe(objects)}')
        name, classes = object_name, objects[object_name]
    elif len(objects) == 1:
        name, classes = next(iter(objects.items()))
    else:
        seurats = [k for k, v in objects.items() if 'Seurat' in v]
        if len(seurats) != 1:
            raise ValueError('RData contains multiple objects; supply object_name. '
                             f'Available objects: {_describe(objects)}')
        name, classes = seurats[0], objects[seurats[0]]
    kind = _object_kind(classes)
    label = '/'.join(classes)
    if kind is None:
        raise ValueError(f'unsupported R object class {label!r}'
                         + (f' (object {name!r})' if name else '')
                         + '; supported: Seurat, SingleCellExperiment, matrix/Matrix'
                         + ('; use read_sc_objects for a list of Seurat objects' if 'list' in classes else ''))
    explicit = list((seurat or {}).get('explicit', ()))
    if kind == 'Seurat':
        _require_packages(packages, ('Matrix', 'jsonlite', 'SeuratObject'), 'Seurat')
        if orientation is not None:
            raise ValueError('orientation applies only to R matrices, not Seurat objects')
        if source_kind is not None:
            raise ValueError('source_kind applies only to SingleCellExperiment/matrix R objects; '
                             'Seurat counts are read from counts_layer')
        options = {k: v for k, v in (seurat or {}).items() if k != 'explicit'}
        return _read_r_adata(path, format=fmt, object_name=name or None, assay=assay, rscript=exe,
                             timeout=timeout, seurat_options=options)
    if explicit:
        raise ValueError(f'{explicit} apply only to Seurat objects; this R object is {label!r}')
    if kind == 'SingleCellExperiment':
        _require_packages(packages, ('Matrix', 'jsonlite', 'SingleCellExperiment', 'SummarizedExperiment'),
                          'SingleCellExperiment')
        if orientation is not None:
            raise ValueError('orientation applies only to R matrices, not SingleCellExperiment objects')
    else:
        _require_packages(packages, ('Matrix', 'jsonlite'), 'matrix')
        if orientation not in ('features_by_cells', 'cells_by_features'):
            raise ValueError('an R matrix requires orientation="features_by_cells" or "cells_by_features"')
        if assay is not None:
            raise ValueError('assay does not apply to an R matrix')
    return _read_r_adata(path, format=fmt, object_name=name or None, assay=assay,
                         orientation=orientation, source_kind=source_kind, rscript=exe,
                         timeout=timeout)


def _seurat_batch_catalog(path, *, rscript=None, timeout=120):
    return _read_r_adata(path, rscript=rscript, timeout=timeout,
                         seurat_options={}, batch_catalog=True)


def _read_r_adata(path, *, format='auto', object_name=None, assay=None,
                  orientation=None, source_kind=None, rscript=None,
                  seurat_options=None, timeout=120, batch_object=None, batch_catalog=False):
    if object_name is not None and (not isinstance(object_name, str) or not object_name.strip()):
        raise TypeError('object_name must be a nonempty string or None')
    path = Path(path)
    fmt = _r_format(path, format)
    if fmt == 'rds' and object_name is not None: raise ValueError('object_name applies only to RData/rda inputs')
    if path.is_dir(): raise ValueError(f'R input path points to a directory: {path}')
    if not path.is_file(): raise FileNotFoundError(path)
    if source_kind not in (None, 'counts', 'unknown'): raise ValueError('source_kind must be counts or unknown')
    exe = _find_rscript(rscript)
    script = Path(__file__).parent / 'R' / 'read_r_object.R'
    with tempfile.TemporaryDirectory(prefix='sctidy-r-') as tmp:
        cmd = [str(exe), '--vanilla', str(script), str(path.resolve()), tmp, fmt,
               object_name or '', assay or '', orientation or '']
        if seurat_options is not None:
            cmd.append(json.dumps(seurat_options))
        if batch_catalog or batch_object is not None:
            cmd.append(json.dumps({'catalog': batch_catalog, 'object': batch_object,
                                   'single_name': path.stem}))
        _run_r(cmd, exe, timeout, 'R object import')
        with open(Path(tmp) / 'manifest.json', encoding='utf-8') as f: m = json.load(f)
        if batch_catalog:
            return m
        def matrix(spec):
            return _read_csc(Path(tmp) / _one(spec['file']))
        def kind(spec, override=None):
            original = _one(spec['kind'])
            if override is not None and original != 'unknown' and override != original: raise ValueError('source_kind conflicts with registered X kind')
            k = override or original
            if k == 'counts':
                v = matrix(spec).data
                if not (np.isfinite(v).all() and (v >= 0).all() and (v == np.floor(v)).all()):
                    raise ValueError('Counts must be finite, nonnegative integer values')
            return k
        xs = m['X']
        mat = matrix(xs)
        obs = _metadata(m.get('obs'), xs['cols'])
        var = _metadata(m.get('var'), xs['rows'])
        if mat.shape != (len(obs), len(var)): raise ValueError('Imported matrix axis mismatch')
        obj = ad.AnnData(X=mat, obs=obs, var=var)
        sources = {'X': {'kind': kind(xs, source_kind), 'location': 'X', 'id': 'X', 'origin': _one(xs['source'])}}
        for name, spec in (m.get('layers') or {}).items():
            if spec['rows'] != xs['rows'] or spec['cols'] != xs['cols']: raise ValueError('Layer axes differ')
            obj.layers[name] = matrix(spec)
            sources['layer:' + name] = {'kind': kind(spec), 'location': 'layer', 'key': name, 'id': 'layer:' + name}
        reductions = {}
        for name, spec in (m.get('reductions') or {}).items():
            key = 'X_' + name
            if spec.get('dense'):
                # Seurat reductions: dims x cells dense float64 with key, assay, stdev, loadings.
                emb = _read_dense(Path(tmp) / _one(spec['file'])).T
                if emb.shape != (obj.n_obs, len(spec['rows'])) or [_one(v) for v in spec['cols']] != list(obj.obs_names):
                    raise ValueError(f'Reduction {name!r} axes do not match the imported cells')
                obj.obsm[key] = np.ascontiguousarray(emb)
            else:
                obj.obsm[key] = matrix(spec).toarray()
            entry = {'key': key, 'source': 'unknown', 'method': 'unknown', 'n_dims': int(obj.obsm[key].shape[1])}
            if spec.get('dense'):
                entry.update({'seurat_key': _one(spec['seurat_key']), 'assay': _one(spec['assay']),
                              'global': bool(_one(spec['global'])),
                              'dim_names': np.asarray([_one(v) for v in spec['rows']], dtype=object),
                              'stdev': np.asarray(spec.get('stdev') or [], dtype=np.float64)})
                if spec.get('total_variance') is not None:
                    entry['total_variance'] = float(_one(spec['total_variance']))
                for part, suffix in (('loadings', ''), ('projected', '_projected')):
                    lspec = spec.get(part)
                    if not lspec:
                        continue
                    # scTidy convention: PCA loadings in varm['PCs'], others in varm[<name>];
                    # rows of features the reduction did not use are zero, listed features are exact.
                    vkey = ('PCs' if name == 'pca' else name) + suffix
                    if vkey in obj.varm:
                        raise ValueError(f'Reduction {name!r} loadings collide with varm[{vkey!r}]')
                    values = _read_dense(Path(tmp) / _one(lspec['file']))
                    feats = [_one(v) for v in lspec['features']]
                    rows = obj.var_names.get_indexer(feats)
                    if values.shape != (len(feats), entry['n_dims']) or (rows < 0).any():
                        raise ValueError(f'Reduction {name!r} {part} axes do not match the imported features')
                    full = np.zeros((obj.n_vars, values.shape[1]), dtype=np.float64)
                    full[rows] = values
                    obj.varm[vkey] = full
                    entry[part + '_key'] = vkey
                    entry[part + '_features'] = np.asarray(feats, dtype=object)
            reductions[name] = entry
        for name, spec in (m.get('loadings') or {}).items():
            obj.varm[name] = matrix(spec).toarray()
        graphs = {}
        for name, spec in (m.get('graphs') or {}).items():
            if name in obj.obsp:
                raise ValueError(f'Duplicate graph {name!r}')
            g = matrix(spec)
            if g.shape != (obj.n_obs, obj.n_obs):
                raise ValueError(f'Graph {name!r} does not match the imported cells')
            obj.obsp[name] = g
            graphs[name] = {'key': name, 'assay': _one(spec['assay']), 'source': 'seurat'}
        report = {k: _one(m.get(k)) for k in ('format', 'object_name', 'class', 'assay', 'orientation')}
        for field in ('default_assay', 'available_assays', 'unconverted_assays', 'unconverted_layers',
                     'counts_sources', 'counts_joined', 'counts_axis_order',
                     'feature_policy', 'missing_feature_semantics', 'counts_feature_coverage'):
            if field in m:
                report[field] = m[field]
        for field in ('default_assay', 'feature_policy', 'missing_feature_semantics'):
            if field in report:
                report[field] = _one(report[field])
        if 'counts_feature_coverage' in report:
            report['counts_feature_coverage'] = {
                name: {k: ([_one(v) for v in value] if k.endswith('_ids') else _one(value))
                       for k, value in spec.items()}
                for name, spec in report['counts_feature_coverage'].items()}
        if 'counts_joined' in m:
            report['counts_joined'] = bool(_one(m['counts_joined']))
            report['counts_axis_order'] = {k: _one(v) for k, v in m['counts_axis_order'].items()}
        if graphs:
            report['graphs'] = graphs
        if 'variable_features' in m:
            report['variable_features'] = np.asarray([_one(v) for v in m['variable_features'] or []], dtype=object)
        if m.get('commands'):
            report['commands'] = pd.DataFrame([{k: _one(c[k]) for k in ('name', 'time_stamp', 'assay_used',
                                                                         'call_string', 'params_json')}
                                               for c in m['commands']])
        report.update(retained={'layers': list(obj.layers), 'obsm': list(obj.obsm), 'varm': list(obj.varm), 'obsp': list(obj.obsp), 'obs': list(obs), 'var': list(var)}, dropped=m.get('dropped', []), warnings=m.get('warnings', []))
        defaults = {'source': 'X'}
        if 'active_ident' in m:
            ident = _one(m['active_ident']); report['active_ident'] = ident
            if ident not in obj.obs: raise ValueError(f'active identity column {ident!r} is absent')
            defaults['idents'] = ident
        obj.uns['sctidy'] = {'schema_version': '1.0', 'sources': sources, 'reductions': reductions, 'defaults': defaults, 'import': report}
        if seurat_options is not None and report.get('assay') == 'Spatial':
            obj.uns['sctidy']['assay'] = 'Spatial'
        for message in report['warnings'] + report['dropped']:
            warnings.warn('R import: ' + message, UserWarning,
                          skip_file_prefixes=(str(Path(__file__).parent) + os.sep,))
    return obj
