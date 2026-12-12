"""Offline synthetic reports and real delivered MGI SQLite regression tests."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3

import pandas as pd
import pytest

from sctidy.core.gene_annotation_db import build_gene_homology_db as build, convert_gene_ids as convert
from sctidy.core._mgi_homology import _HOM, _XREF, _NAMES, _URL

ROOT = Path(__file__).resolve().parents[2]


def manifest(paths, target):
    data = [dict(file=n, url=_URL+n, status=200, bytes=p.stat().st_size,
                 sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                 last_modified='synthetic-fixture', downloaded_at='synthetic-fixture')
            for n,p in zip(_NAMES, paths)]
    target.write_text(json.dumps(data))
    return target


def write_report(path, rows):
    with path.open('w', newline='') as f:
        csv.writer(f, delimiter='\t', lineterminator='\n').writerows(rows)


def native(path, species='hsa'):
    taxid, schema = ('9606','HUMAN_DB') if species=='hsa' else ('10090','MOUSE_DB')
    rows = [('SYMBOL','ONLY','ONLY','ONLY',1),('ENSEMBL','ENSG1','ENSG1','A',2),
            ('ENSEMBL','ENSG1','ENSG1','B',3),('ENSEMBL','ENSG2','ENSG2','ONLY',4),
            ('ENSEMBL','ENSG3','ENSG3','A',5),('ENSEMBL','ENSG3','ENSG3','ONLY',6)]
    with sqlite3.connect(path) as c:
        c.executescript('CREATE TABLE metadata(name TEXT PRIMARY KEY,value TEXT); CREATE TABLE mapping(id_type TEXT,lookup_id TEXT,normalized_id TEXT,gene_symbol TEXT,ordinal INTEGER); CREATE INDEX exact ON mapping(id_type,lookup_id); CREATE INDEX norm ON mapping(id_type,normalized_id);')
        c.executemany('INSERT INTO metadata VALUES (?,?)', dict(schema_version='1',species=species,taxid=taxid,source_version='fixture',source_path='fixture',source_metadata=json.dumps(dict(TAXID=taxid,DBSCHEMA=schema)),source_stat='{}').items())
        c.executemany('INSERT INTO mapping VALUES (?,?,?,?,?)', rows)
    return path


@pytest.fixture
def fixture(tmp_path):
    paths = [tmp_path/n for n in _NAMES]
    def member(cls,tax,sym,ent,mgi=''):
        return [cls, 'human' if tax=='9606' else 'mouse, laboratory',tax,sym,ent,mgi,'','','','','','','']
    members = [member('1','9606','A','1'),member('1','10090','a','11','MGI:11'),
               member('2','9606','B','2'),member('2','10090','b','12','MGI:12'),member('2','10090','c','13','MGI:13'),
               member('3','9606','C','3'),member('3','9606','D','4'),member('3','10090','d','14','MGI:14'),member('3','10090','e','15','MGI:15'),
               member('4','9606','LONE','5'),member('3','10090','d','14','MGI:14')]
    write_report(paths[0], [_HOM,*members])
    cross=[]
    for ent,sym,ens in [('11','a','ENSMUSG11'),('12','b','ENSMUSG12'),('13','c','ENSMUSG13'),('14','d','ENSMUSG14'),('15','e','ENSMUSG15'),('16','new','ENSMUSG16')]:
        row=['']*16; row[0]='MGI:'+ent;row[1]=sym;row[4]=ent;row[9]=ens;row[15]='null';cross.append(row+[''])
    write_report(paths[1],[_XREF,*cross])
    write_report(paths[2],[['A','1','a','MGI:11','MP:0000001, MP:0000002',''],['A','1','a','MGI:11','MP:0000001','']])
    meta=manifest(paths,tmp_path/'manifest.json');db=tmp_path/'mgi.sqlite'
    counts=build(*paths,db,manifest_path=meta)
    return dict(paths=paths,meta=meta,db=db,native=native(tmp_path/'hsa.sqlite'),mouse=native(tmp_path/'mmu.sqlite','mmu'),counts=counts)


def query(f,ids,**kwargs):
    return convert(ids,db_path=f['native'],species='human',target_species='mouse',orthology_db_path=f['db'],**kwargs)


def test_relations_occurrences_order(fixture):
    f=fixture
    r=query(f,['A','B','C','D','A','unknown',"' OR 1=1 --"])
    assert r.index.tolist()==['A','B','B','C','C','D','D','A','unknown',"' OR 1=1 --"]
    assert r.gene_symbol.tolist()[:8]==['a','b','c','d','e','d','e','a']
    assert set(r.source_species)=={'human'} and set(r.target_species)=={'mouse'}
    assert r.attrs['target_species']=='mouse' and 'species_conversion' not in r.attrs
    assert r.relationship_cardinality.tolist()[:5]==['one_to_one','one_to_many','one_to_many','many_to_many','many_to_many']
    assert r.iloc[-2:].gene_symbol.isna().all()
    assert r.iloc[-2:].mapping_status.eq('source_unresolved').all()
    pd.testing.assert_frame_equal(r,query(f,['A','B','C','D','A','unknown',"' OR 1=1 --"]))
    back=convert(['14'],db_path=f['mouse'],species='mouse',target_species='human',orthology_db_path=f['db'])
    assert back.gene_symbol.tolist()==['C','D']
    assert back.relationship_cardinality.eq('many_to_many').all()
    assert query(f,[]).shape==(0,13)
    assert len(query(f,[f'absent{i}' for i in range(1001)]))==1001
    assert len(query(f,['B']*501))==1002


def test_resolution_and_versions(fixture):
    f=fixture
    r=query(f,['ENSG1','ENSG1','1','A','ONLY','LONE','ENSG2'],from_type='auto')
    assert r.index.tolist()==['ENSG1']*6+['1','A','ONLY','LONE','ENSG2']
    assert r.gene_symbol.iloc[:6].tolist()==['a','b','c']*2
    assert r.loc['ONLY','mapping_status']=='resolved_no_homolog'
    assert r.loc['LONE','mapping_status']=='resolved_no_homolog'
    assert pd.isna(r.loc['ENSG2','gene_symbol'])
    assert query(f,['ENSG1.8'],strip_ensembl_version=False).mapping_status.iloc[0]=='source_unresolved'
    assert query(f,['ENSG1.8']).gene_symbol.tolist()==['a','b','c']  # default strips the version
    assert query(f,['ENSG1.8'],strip_ensembl_version=True).gene_symbol.tolist()==['a','b','c']
    r=convert(['ENSMUSG11','ENSMUSG16','new','ENSMUSG11.9'],db_path=f['mouse'],species='mouse',target_species='human',orthology_db_path=f['db'],strip_ensembl_version=False)
    assert r.gene_symbol.iloc[0]=='A'
    assert r.mapping_status.tolist()==['mapped','resolved_no_homolog','resolved_no_homolog','source_unresolved']
    assert convert(['ENSMUSG11.9'],db_path=f['mouse'],species='mouse',target_species='human',orthology_db_path=f['db'],strip_ensembl_version=True).gene_symbol.iloc[0]=='A'
    assert query(f,['A'],from_type='ENTREZID').mapping_status.iloc[0]=='source_unresolved'
    assert query(f,['1'],from_type='SYMBOL').mapping_status.iloc[0]=='source_unresolved'


def test_annotation_only_candidate_not_dropped(fixture):
    r=query(fixture,['ENSG3'])
    assert set(r.source_gene_symbol)=={'A','ONLY'}
    assert r.loc[r.source_gene_symbol=='ONLY','gene_symbol'].isna().all()


@pytest.mark.parametrize('kwargs',[
    {'target_species':'human'}, {'target_species':True}, {'target_species':[]},
    {'target_species':'mmu'}, {'species':'mouse','target_species':'mouse'}, {'species':'hsa'},
    {'species':'rat'}, {'species':None},
    {'strip_ensembl_version':1}, {'from_type':'alias'}, {'orthology_db_path':'https://invalid'},
    {'target_species':None,'orthology_db_path':'bad'}])
def test_invalid_options(fixture,kwargs):
    options=dict(species='human',target_species='mouse',orthology_db_path=fixture['db'],db_path=fixture['native']);options.update(kwargs)
    with pytest.raises((TypeError,ValueError)):convert([],**options)


def test_schema_readonly_atomic(fixture,tmp_path,monkeypatch):
    f=fixture;before=f['db'].read_bytes();native_before=f['native'].read_bytes()
    with pytest.raises(FileExistsError):build(*f['paths'],f['db'],manifest_path=f['meta'])
    with pytest.raises(TypeError):build(*f['paths'],tmp_path/'other',manifest_path=f['meta'],overwrite=1)
    with pytest.raises(ValueError):build(*f['paths'],f['paths'][0],manifest_path=f['meta'],overwrite=True)
    def fail(*args):raise OSError('publication failure')
    monkeypatch.setattr('os.replace',fail)
    with pytest.raises(OSError):build(*f['paths'],f['db'],manifest_path=f['meta'],overwrite=True)
    assert f['db'].read_bytes()==before and not list(tmp_path.glob('.*.tmp'))
    query(f,['A']);assert f['native'].read_bytes()==native_before
    for field,value in [('schema_version','99'),('taxids','["9606"]')]:
        bad=tmp_path/field;shutil.copyfile(f['db'],bad)
        with sqlite3.connect(bad) as c:c.execute('UPDATE metadata SET value=? WHERE name=?',(value,field))
        with pytest.raises(ValueError):convert([],species='human',db_path=f['native'],target_species='mouse',orthology_db_path=bad)
    bad=tmp_path/'taxa';shutil.copyfile(f['db'],bad)
    with sqlite3.connect(bad) as c:
        c.execute("DELETE FROM genes WHERE taxid='10090'")
    with pytest.raises(ValueError):convert([],species='human',db_path=f['native'],target_species='mouse',orthology_db_path=bad)
    with pytest.raises(ValueError):convert([],species='human',db_path=f['native'],target_species='mouse',orthology_db_path=f['native'])
    with pytest.raises(FileNotFoundError):convert([],species='human',db_path=f['native'],target_species='mouse',orthology_db_path=tmp_path/'missing')
    with sqlite3.connect(f['db']) as c:
        assert c.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
        assert not c.execute('PRAGMA foreign_key_check').fetchall()
        assert c.execute('SELECT count(*) FROM phenotypes').fetchone()[0]==2
        assert 'SEARCH' in str(c.execute('EXPLAIN QUERY PLAN SELECT gene_key FROM crossrefs WHERE taxid=? AND id_type=? AND identifier IN (?)',('9606','SYMBOL','A')).fetchall())


@pytest.mark.parametrize('mode',['hash','width','header','taxid','identity','manifest'])
def test_tampered_reports(fixture,mode):
    f=fixture;before=f['db'].read_bytes();p=f['paths'][0]
    rows=list(csv.reader(p.open(),delimiter='\t'))
    if mode=='width':rows[1].append('bad')
    elif mode=='header':rows[0][0]='wrong'
    elif mode=='taxid':rows[1][2]='10116'
    elif mode=='identity':rows.append(rows[1].copy());rows[-1][3]='inconsistent'
    elif mode=='hash':rows[1][3]='different'
    if mode=='manifest':f['meta'].write_text('[]')
    else:
        write_report(p,rows)
        if mode!='hash':manifest(f['paths'],f['meta'])
    with pytest.raises(ValueError):build(*f['paths'],f['db'],manifest_path=f['meta'],overwrite=True)
    assert f['db'].read_bytes()==before


def test_same_species_attrs_and_no_orthology(fixture,monkeypatch):
    from sctidy.core.gene_annotation_db import _query_native
    from sctidy.core import gene_annotation_db
    assert not hasattr(gene_annotation_db,'query_gene_ids')
    ids=['ENSG1','ENSG1','ONLY','missing']
    expected=_query_native(ids,db_path=fixture['native'],species='hsa',strip_ensembl_version=True)
    actual=convert(ids,db_path=fixture['native'],species='human',target_species=None)
    pd.testing.assert_frame_equal(actual,expected);assert actual.attrs==expected.attrs
    def forbidden(*a,**k):raise AssertionError('orthology must not be opened')
    monkeypatch.setattr('sctidy.core._mgi_homology._convert',forbidden)
    pd.testing.assert_frame_equal(convert(ids,db_path=fixture['native'],species='human'),expected)


@pytest.mark.skipif(not all((ROOT/f'annotations/{n}.sqlite').is_file() for n in ('hsa','mmu','mgi_homology')),
                    reason='delivered annotation databases (annotations/*.sqlite) are not available')
def test_official_tp53_and_class_arithmetic():
    db=ROOT/'annotations/mgi_homology.sqlite'
    hashes={s:hashlib.sha256((ROOT/f'annotations/{s}.sqlite').read_bytes()).hexdigest() for s in ('hsa','mmu')}
    for species,ids,mode,target,entrez in [('human',['7157','ENSG00000141510','TP53'],'mouse','Trp53','22059'),('mouse',['22059','ENSMUSG00000059552','Trp53'],'human','TP53','7157')]:
        r=convert(ids,species=species,target_species=mode)
        assert r.gene_symbol.tolist()==[target]*3
        assert r.target_entrez_id.tolist()==[entrez]*3
        assert r.mapping_status.eq('mapped').all()
    with sqlite3.connect(db) as c:
        assert c.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
        assert not c.execute('PRAGMA foreign_key_check').fetchall()
        meta=dict(c.execute('SELECT name,value FROM metadata'))
        for table,count in json.loads(meta['counts']).items():assert c.execute('SELECT count(*) FROM '+table).fetchone()[0]==count
        assert c.execute('SELECT count(DISTINCT class_key) FROM members').fetchone()[0]==21928
        cls=c.execute("SELECT m.class_key FROM members m JOIN genes g USING(gene_key) GROUP BY m.class_key HAVING sum(g.taxid='9606')>=1 AND sum(g.taxid='10090')>=1 AND (sum(g.taxid='9606')>1 OR sum(g.taxid='10090')>1) ORDER BY m.class_key LIMIT 1").fetchone()[0]
        source=c.execute("SELECT g.entrez_id FROM members m JOIN genes g USING(gene_key) WHERE m.class_key=? AND g.taxid='9606' ORDER BY g.entrez_id",(cls,)).fetchall()
        expected=set(c.execute("SELECT s.entrez_id,t.entrez_id FROM members a JOIN genes s ON s.gene_key=a.gene_key JOIN members b ON a.class_key=b.class_key JOIN genes t ON t.gene_key=b.gene_key WHERE a.class_key=? AND s.taxid='9606' AND t.taxid='10090'",(cls,)))
    r=convert([x[0] for x in source],species='human',from_type='ENTREZID',target_species='mouse')
    actual=set(r.loc[r.mgi_class_key==cls,['source_entrez_id','target_entrez_id']].itertuples(index=False,name=None))
    assert actual==expected
    for s,h in hashes.items():assert hashlib.sha256((ROOT/f'annotations/{s}.sqlite').read_bytes()).hexdigest()==h
