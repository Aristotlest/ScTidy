"""Local MGI report implementation. No network, sequences, or disease inference."""
import csv
import hashlib
import json
import os
import re
import sqlite3
import tempfile
from contextlib import closing

import pandas as pd

_HOM = ['DB Class Key', 'Common Organism Name', 'NCBI Taxon ID', 'Symbol', 'EntrezGene ID', 'Mouse MGI ID', 'HGNC ID', 'OMIM Gene ID', 'Genetic Location', 'Genome Coordinates (mouse: GRCm39 human: GRCh38)', 'Nucleotide RefSeq IDs', 'Protein RefSeq IDs', 'SWISS_PROT IDs']
_XREF = ['MGI Accession ID', 'Marker Symbol', 'Marker Name', 'Feature Type', 'EntrezGene ID', 'NCBI Gene chromosome', 'NCBI Gene start', 'NCBI Gene end', 'NCBI Gene strand', 'Ensembl Gene ID', 'Ensembl Gene chromosome', 'Ensembl Gene start', 'Ensembl Gene end', 'Ensembl Gene strand', 'CCDS IDs', 'HGNC ID']
_NAMES = ['HOM_MouseHumanSequence.rpt', 'HGNC_AllianceHomology.rpt', 'HMD_HumanPhenotype.rpt']
_URL = 'https://www.informatics.jax.org/downloads/reports/'


def _missing(value):
    return None if value in ('', 'null') else value


def _rows(path, header=None):
    with path.open(encoding='utf-8', newline='') as handle:
        reader = csv.reader(handle, delimiter='\t')
        if header is not None and next(reader, None) != header:
            raise ValueError(f'invalid report header: {path.name}')
        width = len(header) if header else 5
        for line, row in enumerate(reader, 2 if header else 1):
            if len(row) == width + 1 and row[-1] == '':
                row.pop()
            if len(row) != width:
                raise ValueError(f'invalid report row width: {path.name}:{line}')
            yield row


def _required(value, pattern=None):
    if not value or not value.strip() or value == 'null' or (pattern and not re.fullmatch(pattern, value)):
        raise ValueError(f'invalid required report field: {value!r}')
    return value


def _build(homology_path, crossrefs_path, phenotype_path, db_path, *, manifest_path, overwrite=False):
    from sctidy.core.gene_annotation_db import _path
    if not isinstance(overwrite, bool):
        raise TypeError('overwrite must be bool')
    paths = [_path(p) for p in (homology_path, crossrefs_path, phenotype_path)]
    manifest_path, target = _path(manifest_path), _path(db_path)
    for source in [*paths, manifest_path]:
        if source == target or (target.exists() and os.path.samefile(source, target)):
            raise ValueError('target must not replace an input')
    if target.exists() and not overwrite:
        raise FileExistsError(str(target))
    manifest = json.loads(manifest_path.read_text())
    if not isinstance(manifest, list):
        raise ValueError('manifest must contain report metadata records')
    provenance = []
    for name, path in zip(_NAMES, paths):
        records = [r for r in manifest if isinstance(r, dict) and r.get('file') == name]
        if len(records) != 1:
            raise ValueError('missing or duplicate source manifest entry')
        record = records[0]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if (record.get('url') != _URL + name or record.get('sha256') != digest or
                record.get('bytes') != path.stat().st_size or record.get('status') != 200 or
                not record.get('last_modified') or not record.get('downloaded_at')):
            raise ValueError(f'source metadata/checksum mismatch: {name}')
        provenance.append(dict(record))
    genes, members, xrefs, phenotypes = {}, set(), set(), set()
    mgi_keys = {}

    def gene(taxid, entrez, symbol, mgi=None, hgnc=None):
        _required(symbol)
        key = (f'{taxid}:{mgi}:Entrez:{entrez}' if entrez else f'{taxid}:{mgi}') if mgi else f'{taxid}:Entrez:{entrez}'
        old = genes.get(key)
        values = (taxid, entrez, symbol, mgi, hgnc)
        if old:
            if old[:3] != values[:3] or any(a and b and a != b for a, b in zip(old[3:], values[3:])):
                raise ValueError(f'inconsistent stable gene identity: {key}')
            values = tuple(a or b for a, b in zip(old, values))
        genes[key] = values
        if mgi:
            keys = mgi_keys.setdefault(mgi, set())
            if any(genes[k][2] != symbol for k in keys):
                raise ValueError('MGI ID has inconsistent symbol')
            keys.add(key)
        xrefs.add((taxid, 'SYMBOL', symbol, key))
        if entrez:
            xrefs.add((taxid, 'ENTREZID', entrez, key))
        return key

    taxa = set()
    for row in _rows(paths[0], _HOM):
        cls, _, taxid, symbol, entrez, mgi, hgnc = row[:7]
        _required(cls, r'[0-9]+'); _required(entrez, r'[0-9]+')
        if taxid not in ('9606', '10090'):
            raise ValueError('unexpected homology TAXID')
        taxa.add(taxid)
        mgi, hgnc = _missing(mgi), _missing(hgnc)
        if taxid == '10090':
            _required(mgi, r'MGI:[0-9]+')
        elif mgi:
            raise ValueError('human member unexpectedly carries mouse MGI ID')
        key = gene(taxid, entrez, symbol, mgi, hgnc)
        # Repeated stable members are deduplicated only after identity consistency checks.
        members.add((cls, key))
    if taxa != {'9606', '10090'}:
        raise ValueError('homology report requires both TAXIDs')
    seen_mgi = set()
    for row in _rows(paths[1], _XREF):
        mgi, symbol = row[:2]
        _required(mgi, r'MGI:[0-9]+')
        if mgi in seen_mgi:
            raise ValueError('duplicate crossreference MGI ID')
        seen_mgi.add(mgi)
        entrez, ensembl, hgnc = (_missing(row[i]) for i in (4, 9, 15))
        if entrez:
            _required(entrez, r'[0-9]+')
        keys = sorted(mgi_keys.get(mgi, set()))
        if entrez and keys:
            # Exact stable MGI bridge handles report-specific replaced Entrez IDs.
            matched = [k for k in keys if genes[k][1] == entrez]
            keys = matched or keys
            keys = [gene('10090', genes[k][1], symbol, mgi, hgnc) for k in keys]
            for key in keys:
                xrefs.add(('10090', 'ENTREZID', entrez, key))
        elif entrez:
            keys = [gene('10090', entrez, symbol, mgi, hgnc)]
        elif keys:
            keys = [gene('10090', genes[k][1], symbol, mgi, hgnc) for k in keys]
        else:
            keys = [gene('10090', None, symbol, mgi, hgnc)]
        if ensembl:
            _required(ensembl, r'ENSMUSG[0-9]+')
            for key in sorted(set(keys) | mgi_keys.get(mgi, set())):
                xrefs.add(('10090', 'ENSEMBL', ensembl, key))
    for human_symbol, entrez, mouse_symbol, mgi, mpids in _rows(paths[2]):
        _required(human_symbol); _required(entrez, r'[0-9]+')
        _required(mouse_symbol); _required(mgi, r'MGI:[0-9]+')
        # Phenotype report stays separate; it is not an independent orthology source.
        for mpid in mpids.split(',') if mpids else []:
            mpid = mpid.strip(); _required(mpid, r'MP:[0-9]+')
            phenotypes.add((entrez, human_symbol, mgi, mouse_symbol, mpid))
    if not members or not seen_mgi:
        raise ValueError('empty source report')
    temporary = None
    try:
        fd, temporary = tempfile.mkstemp(prefix='.' + target.name + '-', suffix='.tmp', dir=target.parent)
        os.close(fd)
        with sqlite3.connect(temporary) as con:
            con.execute('PRAGMA foreign_keys=ON')
            con.executescript('''
                CREATE TABLE metadata(name TEXT PRIMARY KEY,value TEXT NOT NULL);
                CREATE TABLE genes(gene_key TEXT PRIMARY KEY,taxid TEXT NOT NULL CHECK(taxid IN ('9606','10090')),entrez_id TEXT,symbol TEXT NOT NULL,mgi_id TEXT,hgnc_id TEXT);
                CREATE TABLE classes(class_key TEXT PRIMARY KEY);
                CREATE TABLE members(class_key TEXT REFERENCES classes(class_key),gene_key TEXT REFERENCES genes(gene_key),PRIMARY KEY(class_key,gene_key));
                CREATE TABLE crossrefs(taxid TEXT NOT NULL,id_type TEXT NOT NULL,identifier TEXT NOT NULL,gene_key TEXT REFERENCES genes(gene_key),PRIMARY KEY(taxid,id_type,identifier,gene_key));
                CREATE TABLE phenotypes(human_entrez_id TEXT,human_symbol TEXT,mouse_mgi_id TEXT,mouse_symbol TEXT,mpid TEXT,PRIMARY KEY(human_entrez_id,mouse_mgi_id,mpid));
                CREATE INDEX members_gene ON members(gene_key,class_key);
                CREATE INDEX genes_taxid ON genes(taxid,gene_key);
            ''')
            con.executemany('INSERT INTO genes VALUES (?,?,?,?,?,?)', [(key, *value) for key, value in sorted(genes.items())])
            con.executemany('INSERT INTO classes VALUES (?)', [(key,) for key in sorted({c for c, _ in members})])
            con.executemany('INSERT INTO members VALUES (?,?)', sorted(members))
            con.executemany('INSERT INTO crossrefs VALUES (?,?,?,?)', sorted(xrefs))
            con.executemany('INSERT INTO phenotypes VALUES (?,?,?,?,?)', sorted(phenotypes))
            counts = {t: con.execute('SELECT count(*) FROM ' + t).fetchone()[0] for t in ('genes', 'classes', 'members', 'crossrefs', 'phenotypes')}
            if counts['genes'] != len(genes) or counts['members'] != len(members) or con.execute('PRAGMA foreign_key_check').fetchall():
                raise ValueError('homology count/foreign key validation failed')
            metadata = {'schema_version': '1', 'taxids': json.dumps(['9606', '10090']), 'origin': 'MGI current Alliance homology classes', 'sources': json.dumps(provenance, sort_keys=True), 'counts': json.dumps(counts, sort_keys=True)}
            con.executemany('INSERT INTO metadata VALUES (?,?)', metadata.items())
            if con.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                raise ValueError('homology integrity validation failed')
        if target.exists() and not overwrite:
            raise FileExistsError(str(target))
        os.replace(temporary, target); temporary = None
        return counts
    except sqlite3.DatabaseError as exc:
        raise ValueError(f'invalid MGI database: {exc}') from exc
    finally:
        if temporary is not None:
            os.unlink(temporary)


def _convert(native, *, species, from_type, strip_ensembl_version, orthology_db_path):
    from sctidy.core.gene_annotation_db import _ro, _path, _columns, _base, _SPECIES
    from sctidy.core.gene_annotation_db import _internal_orthology_db_path
    path = _internal_orthology_db_path() if orthology_db_path is None else _path(orthology_db_path)
    taxid = _SPECIES[species][0]
    target_species = 'mmu' if species == 'hsa' else 'hsa'
    target_taxid = _SPECIES[target_species][0]
    # user-facing names in the output rows/attrs; internal keys stay hsa/mmu
    source_name, target_name = {'hsa': 'human', 'mmu': 'mouse'}[species], {'hsa': 'human', 'mmu': 'mouse'}[target_species]
    candidates = {}
    for identifier, symbol in zip(native.index, native.gene_symbol):
        values = candidates.setdefault(identifier, [])
        if pd.notna(symbol) and symbol not in values:
            values.append(symbol)
    try:
        with closing(_ro(path)) as con:
            _columns(con, {'metadata': ('name','value'), 'genes': ('gene_key','taxid','entrez_id','symbol','mgi_id','hgnc_id'), 'members': ('class_key','gene_key'), 'classes': ('class_key',), 'crossrefs': ('taxid','id_type','identifier','gene_key'), 'phenotypes': ('human_entrez_id','mouse_mgi_id','mpid')})
            meta = dict(con.execute('SELECT name,value FROM metadata'))
            if meta.get('schema_version') != '1' or json.loads(meta.get('taxids', 'null')) != ['9606', '10090']:
                raise ValueError('homology database schema/version/TAXID mismatch')
            sources = json.loads(meta.get('sources', 'null'))
            if not isinstance(sources, list) or len(sources) != 3 or not meta.get('origin'):
                raise ValueError('missing homology provenance')
            if set(row[0] for row in con.execute('SELECT DISTINCT taxid FROM genes')) != {'9606','10090'}:
                raise ValueError('homology gene TAXID mismatch')

            def fetch(kind, keys):
                result = {}
                keys = sorted(set(keys))
                for start in range(0, len(keys), 400):
                    chunk = keys[start:start+400]
                    sql = 'SELECT identifier,gene_key FROM crossrefs WHERE taxid=? AND id_type=? AND identifier IN (' + ','.join('?' for _ in chunk) + ') ORDER BY identifier,gene_key'
                    for key, gene in con.execute(sql, [taxid, kind, *chunk]):
                        result.setdefault(key, []).append(gene)
                return result

            ids = list(candidates)
            symbols = fetch('SYMBOL', ids + [s for values in candidates.values() for s in values])
            ensembl = fetch('ENSEMBL', [_base(x, species) if strip_ensembl_version else x for x in ids])
            entrez = fetch('ENTREZID', ids)
            resolved = {}
            for identifier in ids:
                if from_type == 'SYMBOL' or (from_type == 'auto' and (identifier in symbols or identifier in candidates[identifier])):
                    keys = symbols.get(identifier, [])
                elif from_type == 'ENTREZID' or (from_type == 'auto' and re.fullmatch(r'[0-9]+', identifier)):
                    keys = entrez.get(identifier, [])
                else:
                    lookup = _base(identifier, species) if strip_ensembl_version else identifier
                    keys = ensembl.get(lookup, [])
                    if not keys:
                        # The annotation snapshot has SYMBOL candidates, not stable Entrez links.
                        keys = [key for symbol in candidates[identifier] for key in symbols.get(symbol, [])]
                resolved[identifier] = sorted(set(keys))
            all_keys = sorted({key for values in resolved.values() for key in values})
            genes, edges = {}, {}
            for start in range(0, len(all_keys), 400):
                chunk = all_keys[start:start+400]
                slots = ','.join('?' for _ in chunk)
                for row in con.execute('SELECT gene_key,symbol,entrez_id,mgi_id FROM genes WHERE gene_key IN (' + slots + ')', chunk):
                    genes[row[0]] = row[1:]
                sql = '''SELECT s.gene_key,s.class_key,t.gene_key,g.symbol,g.entrez_id,g.mgi_id,
                    (SELECT count(*) FROM members a JOIN genes b USING(gene_key) WHERE a.class_key=s.class_key AND b.taxid=?),
                    (SELECT count(*) FROM members a JOIN genes b USING(gene_key) WHERE a.class_key=s.class_key AND b.taxid=?)
                    FROM members s JOIN members t ON s.class_key=t.class_key JOIN genes g ON g.gene_key=t.gene_key
                    WHERE s.gene_key IN (''' + slots + ''') AND g.taxid=? ORDER BY s.gene_key,s.class_key,t.gene_key'''
                for row in con.execute(sql, [taxid, target_taxid, *chunk, target_taxid]):
                    edges.setdefault(row[0], []).append(row[1:])
    except (sqlite3.DatabaseError, json.JSONDecodeError) as exc:
        raise ValueError(f'invalid homology SQLite database: {exc}') from exc
    # Reconstruct input occurrences from the native rows (candidate repeats are contiguous).
    # A native query may repeat the same ID; its candidate multiplicity is known here.
    occurrences = []
    offset = 0
    native_ids = native.index.tolist()
    while offset < len(native_ids):
        identifier = native_ids[offset]
        occurrences.append(identifier)
        offset += max(1, len(candidates[identifier]))
    rows, index = [], []
    for identifier in occurrences:
        keys = resolved[identifier]
        if not keys:
            for symbol in candidates[identifier] or [None]:
                rows.append([None, symbol, source_name, target_name, None, None, None, None, None, None, None, 'resolved_no_homolog' if symbol else 'source_unresolved'])
                index.append(identifier)
        if keys:
            represented = {genes[key][0] for key in keys}
            for symbol in candidates[identifier]:
                if symbol not in represented and not symbols.get(symbol):
                    rows.append([None, symbol, source_name, target_name, None, None, None, None, None, None, None, 'resolved_no_homolog', None])
                    index.append(identifier)
        for key in keys:
            symbol, source_entrez, source_mgi = genes[key]
            for edge in edges.get(key) or [None]:
                if edge:
                    cls, target_key, target_symbol, target_entrez, target_mgi, ns, nt = edge
                    cardinality = ('one' if ns == 1 else 'many') + '_to_' + ('one' if nt == 1 else 'many')
                    row = [target_symbol, symbol, source_name, target_name, key, target_key, source_entrez, target_entrez, source_mgi, target_mgi, cls, 'mapped']
                else:
                    row = [None, symbol, source_name, target_name, key, None, source_entrez, None, source_mgi, None, None, 'resolved_no_homolog']
                    cardinality = None
                rows.append(row + [cardinality]); index.append(identifier)
    columns = ['gene_symbol','source_gene_symbol','source_species','target_species','source_gene_id','target_gene_id','source_entrez_id','target_entrez_id','source_mgi_id','target_mgi_id','mgi_class_key','mapping_status','relationship_cardinality']
    # Pad unresolved rows with missing cardinality, never a fabricated target.
    rows = [row + [None] if len(row) == len(columns)-1 else row for row in rows]
    result = pd.DataFrame(rows, columns=columns, index=pd.Index(index, name='feature_id'), dtype=object)
    result.attrs.update(native.attrs)
    result.attrs.update(orthology_db_path=str(path), orthology_metadata=meta, orthology_sources=sources, target_species=target_name, target_taxid=target_taxid, edge_origin='MGI Alliance homology-class crossproduct; not independent pair certification', ensembl_bridge='direct mouse Ensembl crossref when present; otherwise all exact snapshot SYMBOL candidates to MGI stable genes; no stable Entrez crosswalk assumed')
    return result
