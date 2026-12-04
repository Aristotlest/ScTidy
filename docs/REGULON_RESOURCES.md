# Regulon reference-resource registry

`sc_regulon_resources.py` is a standalone SQLite metadata tool, not a run/results database. It depends only on the Python standard library and pandas, and does not import pySCENIC, ctxcore or pyarrow. It is not connected to the facade, and it never builds a database, downloads, selects reference databases or saves analysis results automatically.

```python
from sctidy.sc_regulon_resources import create_resource_db, register_resources, query_resources

create_resource_db("/explicit/existing/directory/resources.sqlite")
register_resources("/explicit/existing/directory/resources.sqlite", [{
    "species": "human", "assembly": "hg38", "resource_kind": "ranking",
    "path": "/original/resources/hg38_rankings.feather",
    "window": "500bp_up_100bp_down", "version": "v10_clust",
    "source_url": None, "source_date": None,
}])
resources = query_resources("/explicit/existing/directory/resources.sqlite",
                            species="human", verify_hash=True)
```

## Conventions

- `create_resource_db(db_path)`: explicitly creates a new database; the parent directory must exist. An existing file is not overwritten. Returns an absolute `Path`.
- `register_resources(db_path, resources)`: a non-empty list/tuple whose items are metadata dicts; returns `None`. Only `human/hg38` and `mouse/mm10` are allowed, and kind is `ranking`, `motif_annotations` or `tf`. `species/assembly/resource_kind/path/version` are required, and ranking also requires `window`; for other kinds window may be `None`. Version and window are declared explicitly by the caller; there are no scientific defaults.
- `source_url/source_date` may be omitted or `None`. If the date is known, it must be the real source date `YYYY-MM-DD`; a local mtime or download date must not be passed off as the official release date. A URL is a declaration of source and does not prove the official identity of the file; leave it empty if unknown.
- You can pass `expected_sha256` (lowercase 64-character hex). Registration still streams the real file and writes only on a match; a digest from the caller cannot replace the actual measurement. The database stores the absolute original path, SHA256, byte count and the actual verification time. Resources are not copied, converted or cleaned. All validation happens before writing to SQLite, and one batch is written in one transaction.
- The logical identity is `(species, assembly, resource_kind, window, version)`. If identity, path, bytes and source are all the same, the call is idempotent and writes nothing. Same identity or path with different content/metadata raises an error and is not overwritten silently; for independent, different source sets, use different versions explicitly.
- Empty files, missing files, `.part`, mismatches with the declared species/assembly, and assembly file names that clearly contradict it are all rejected. Feather keeps its original format; the V2 header/footer envelope is checked to catch obvious truncation, which **is not a validation of the native Arrow/ctxcore format, the index or the biological identity**. A native pre-check must be done in a separate backend environment before use; this tool does not force that environment to be installed. motif `.tbl`/TF files are only registered; their contents are not parsed or modified.
- `query_resources(db_path, *, species=None, assembly=None, resource_kind=None, verify_hash=False, limit=None)` returns a single DataFrame, sorted deterministically by identity/path. Only the readability, size and ranking envelope of the selected records are checked; missing or inconsistent files raise an error. `limit=0` is valid, bool cannot stand in for an integer, and `verify_hash` must be a strict bool.
- `available=True` means the readability/size check passed this time. Without rehashing, `hash_verified` is the nullable boolean `NA`, and it cannot claim that the current bytes match the old digest; it is True only when a comparison with `verify_hash=True` passes in that call. `hash_checked_at` is the verification time at registration, not the latest query time. No cache is written and the database is not updated; external file changes after the check are outside the guarantee.
- `license_status` is fixed to `unverified`, and there is no license certification entry point. A source URL or a passed download check does not mean you have redistribution rights. Neither the resources nor the registry database are packaged automatically with the code.

## Current boundaries

The first version of this module only added the resource registry, synthetic unittests and this document; it did not change the API manifest or GRN/CTX/AUC/pipeline/facade at that time. The registry API was later added to the manifest, but it is still not connected automatically to analysis or the facade. That the registry runs on Python 3.12 does not by itself mean CTX runs. Later, the native synthetic GRN → CTX → regulon → AUCell chain in the main environment with Python 3.12.16 passed 45/45 checks. It relies on two local compatibility patches: three `np.object` in pySCENIC `transform.py` changed to `object`, and ctxcore `__init__.py` switched from `pkg_resources` to `importlib.metadata`; and `DASK_DATAFRAME__QUERY_PLANNING=False` is set explicitly before import. The versions of the original 111 distribution packages stayed unchanged, 37 distribution packages were added, and all 148 versions stayed unchanged during the compatibility fix. This does not mean the unpatched upstream software runs directly, and it is not a validation on real biological data. The memory estimate is a pre-run estimate, not a hard RSS limit; the registry itself does not provide memory protection for analysis.
