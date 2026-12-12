"""Explicit live KEGG REST (membership, names, categories) and read-only versioned GO snapshot access."""
from __future__ import annotations

from functools import lru_cache
import re
import zlib


_CONNECT_TIMEOUT, _READ_TIMEOUT = 15, 120


def _fetch(url):
    """GET ``url`` with a 15 s connect and 120 s read timeout; raise on HTTP errors."""
    import http.client
    import urllib.request

    class _Connection(http.client.HTTPSConnection):
        def connect(self):
            super().connect()
            self.sock.settimeout(_READ_TIMEOUT)

    class _Handler(urllib.request.HTTPSHandler):
        def https_open(self, req):
            return self.do_open(_Connection, req)

    opener = urllib.request.build_opener(_Handler)
    with opener.open(url, timeout=_CONNECT_TIMEOUT) as response:
        charset = response.headers.get_content_charset() or 'utf-8'
        return response.read().decode(charset)


def _kegg_get(endpoint, parse):
    """GET ``rest.kegg.jp/<endpoint>`` and ``parse`` the text; every failure raises RuntimeError."""
    import http.client
    import urllib.error
    url = 'https://rest.kegg.jp/' + endpoint
    try:
        return parse(_fetch(url))
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as exc:
        raise RuntimeError(f'KEGG live REST request failed at {url}: {exc}; no offline fallback.') from exc


def _two_columns(text):
    rows = [line.split('\t') for line in text.splitlines() if line.strip()]
    if not rows or any(len(row) != 2 for row in rows):
        raise ValueError('empty or malformed two-column KEGG response')
    return rows


def _rest(endpoint):
    return _kegg_get(endpoint, _two_columns)


def _br08901(text):
    """``{map number: (category, subcategory)}`` from the A/B/C levels of KEGG BRITE br08901."""
    categories, category, subcategory = {}, None, None
    for line in text.splitlines():
        level, body = line[:1], line[1:].strip()
        if level == 'A':
            category, subcategory = body, None
        elif level == 'B':
            subcategory = body
        elif level == 'C':
            number = body.split(None, 1)[0] if body else ''
            if category is None or subcategory is None or not re.fullmatch(r'\d{5}', number):
                raise ValueError(f'malformed br08901 line {line!r}')
            categories[number] = (category, subcategory)
    if not categories:
        raise ValueError('empty or malformed br08901 hierarchy')
    return categories


@lru_cache(maxsize=1)
def _kegg_categories():
    """Live KEGG pathway categories (BRITE br08901), the source of clusterProfiler's table.

    clusterProfiler 4.22 ``append_kegg_category`` downloads a table derived from the same
    hierarchy from the YuLab server at call time; scTidy reads br08901 from KEGG REST.
    """
    return _kegg_get('get/br:br08901', _br08901)


@lru_cache(maxsize=4)
def _kegg_data(code, key_type='ncbi-geneid'):
    """Pathway gene sets and names as clusterProfiler ``download_KEGG(code, 'KEGG', key_type)``.

    ``'ncbi-geneid'`` converts KEGG gene IDs through ``conv/ncbi-geneid`` (enrichKEGG
    ``keyType = "ncbi-geneid"``); ``'kegg'`` keeps the KEGG gene IDs (the enrichKEGG default),
    which for hsa/mmu are Entrez IDs but also cover genes without a conversion entry.
    """
    if key_type not in ('ncbi-geneid', 'kegg'):
        raise ValueError("key_type must be 'ncbi-geneid' or 'kegg'")
    links = _rest(f'link/{code}/pathway')
    names = _rest(f'list/pathway/{code}')
    convert = None
    if key_type == 'ncbi-geneid':
        convert = {}
        for source,target in _rest(f'conv/ncbi-geneid/{code}'):
            convert.setdefault(source.split(':')[-1],set()).add(target.split(':')[-1])
    descriptions = {term.split(':')[-1]:re.sub(r'\s-\s[^-]+$','',name) for term,name in names}
    sets = {}
    for term,gene in links:
        term, gene = term.split(':')[-1],gene.split(':')[-1]
        if term not in descriptions:
            continue
        if convert is None:
            sets.setdefault(term,set()).add(gene)
        elif gene in convert:
            sets.setdefault(term,set()).update(convert[gene])
    if not sets:
        raise RuntimeError(f'KEGG REST returned no {key_type} pathway annotations for {code}')
    return sets, descriptions


def _go_path(name='go_3.24.sqlite'):
    from sctidy.core.gene_annotation_db import _annotation_file
    return _annotation_file(name, 'go_keys' if name == 'go_3.24_keys.sqlite' else 'go')


@lru_cache(maxsize=4)
def _go_keys(code, key_type):
    """OrgDb 3.24.6 (ENTREZID, key) pairs in OrgDb row order; key_type SYMBOL/ENSEMBL."""
    from sctidy.core.gene_annotation_db import _ro
    from contextlib import closing
    with closing(_ro(_go_path('go_3.24_keys.sqlite'))) as con:
        meta = dict(con.execute('SELECT name,value FROM metadata'))
        if meta.get('schema_version') != 'go-keys-1':
            raise ValueError('Unsupported GO key snapshot schema')
        row = con.execute('SELECT pairs FROM key_map WHERE species=? AND key_type=?',
                          (code,key_type)).fetchone()
    if row is None:
        raise ValueError(f'No {key_type} keys for {code} in the GO key snapshot')
    text = zlib.decompress(row[0]).decode('ascii')
    return tuple(tuple(line.split('\t')) for line in text.split('\n') if line)


@lru_cache(maxsize=6)
def _go_data(code,ontology):
    from sctidy.core.gene_annotation_db import _ro
    from contextlib import closing
    with closing(_ro(_go_path())) as con:
        meta = dict(con.execute('SELECT name,value FROM metadata'))
        if meta.get('schema_version') != 'ora-go-1':
            raise ValueError('Unsupported GO snapshot schema')
        terms = {t:desc for t,desc in con.execute('SELECT id,description FROM term WHERE ontology=?',(ontology,))}
        sets = {term:set(zlib.decompress(blob).decode().split(',')) for term,blob in
                con.execute('SELECT term_id,genes FROM membership WHERE species=? AND ontology=?',(code,ontology))}
        graph = {}
        for child,parent,relation,ordinal in con.execute(
                'SELECT child,parent,relationship,ordinal FROM edge WHERE ontology=? ORDER BY ordinal',(ontology,)):
            graph.setdefault(child,[]).append((parent,relation,ordinal))
        ancestors = dict(con.execute('SELECT id,n FROM ancestor_count WHERE ontology=?',(ontology,)))
    return sets,terms,graph,ancestors


@lru_cache(maxsize=2)
def _symbol_to_entrez(code):
    # The existing converter maps TO symbol. Reuse it to validate native symbols,
    # then invert its same shipped ENTREZID->SYMBOL relation (not an R subprocess).
    from sctidy.core.gene_annotation_db import _internal_db_path, _ro
    from contextlib import closing
    result = {}
    with closing(_ro(_internal_db_path(code))) as con:
        for entrez,symbol in con.execute("SELECT lookup_id,gene_symbol FROM mapping WHERE id_type='ENTREZID' ORDER BY ordinal"):
            result.setdefault(symbol,[]).append(entrez)
    return result


def _map_symbols(symbols, code):
    from sctidy.core.gene_annotation_db import convert_gene_ids
    from sctidy.core._species import species_from_code
    symbols = list(dict.fromkeys(str(s) for s in symbols if s is not None and str(s)))
    if not symbols:
        return []
    native = convert_gene_ids(symbols,species=species_from_code(code),from_type='SYMBOL')
    valid = set(native.loc[native.gene_symbol.notna(),'gene_symbol'])
    lookup = _symbol_to_entrez(code)
    return list(dict.fromkeys(g for s in symbols if s in valid for g in lookup.get(s,())))
