"""Real sparse MTX IO and mock-command end-to-end backend tests (no real FASTQ)."""
from pathlib import Path
import gzip
import shutil
import sys
from types import SimpleNamespace
import numpy as np
import pytest
from scipy import io, sparse
from threadpoolctl import threadpool_limits
from sctidy.fastq import omics_workflow as fw
from sctidy.fastq import starsolo_workflow as sw
from tests.fastq.test_fastq_workflow import setup_paths, synthetic_cellranger, write_10x_h5


def inputs(tmp_path):
    fq, ref = setup_paths(tmp_path)
    genome = tmp_path/'index'; genome.mkdir()
    for n in ('Genome','SA','SAindex','genomeParameters.txt'):
        (genome/n).write_text('synthetic')
    wl = tmp_path/'whitelist.txt'; wl.write_text('AAAC\n')
    return fq, ref, genome, wl


def write_matrix(path, values, zipped=False):
    with threadpool_limits(limits=1):
        io.mmwrite(path, sparse.coo_matrix(np.asarray(values)))
    if zipped:
        with gzip.open(str(path)+'.gz','wb') as stream:
            stream.write(path.read_bytes())
        path.unlink()


def solo(root, zipped=False, columns=3):
    filtered=root/'Solo.out/Gene/filtered'; raw=root/'Solo.out/Velocyto/raw'
    for folder, genes, bars in ((filtered,['id1','id2'],['AAAC-1','CCCG-2']), (raw,['id2','extra','id1'],['CCCG-2','extra-1','AAAC-1'])):
        folder.mkdir(parents=True,exist_ok=True)
        for name, text in [('features.tsv',''.join(g+'\tSYM'+ ('\tGene Expression' if columns==3 else '')+'\n' for g in genes)),('barcodes.tsv','\n'.join(bars)+'\n')]:
            if zipped:
                with gzip.open(folder/(name+'.gz'),'wt') as f: f.write(text)
            else: (folder/name).write_text(text)
    write_matrix(filtered/'matrix.mtx', [[2,0],[0,3]],zipped)
    for k in ('spliced','unspliced','ambiguous'):
        write_matrix(raw/(k+'.mtx'), [[20,0,10],[1,1,1],[30,0,40]],zipped)
    (root/'Aligned.sortedByCoord.out.bam').touch()
    return root


@pytest.mark.parametrize('zipped,columns',[(False,2),(True,3)])
def test_sparse_reader_alignment_roundtrip_no_input_mutation(tmp_path,zipped,columns):
    root=solo(tmp_path/'run',zipped,columns)
    before={p:p.read_bytes() for p in root.rglob('*') if p.is_file()}
    obj=sw.read_starsolo_velocity(root,sample_id='S1',output_h5ad=tmp_path/'result.h5ad')
    from sctidy.io.object_io import read_sc_object
    back=read_sc_object(tmp_path/'result.h5ad')
    assert obj.validate(strict=True)['registered'] and back.validate(strict=True)['registered']
    assert all(sparse.issparse(obj.adata.layers[k]) for k in ('counts','spliced','unspliced','ambiguous'))
    np.testing.assert_array_equal(obj.adata.layers['spliced'].toarray(),[[40,10],[30,20]])
    np.testing.assert_array_equal(obj.adata.X.toarray(),[[2,0],[0,3]])
    # load_samples conventions: bare barcodes, Seurat symbols (SYM, SYM.1), IDs in var['gene_ids']
    assert obj.adata.obs_names.tolist()==['AAAC-1','CCCG-2']
    assert obj.adata.var_names.tolist()==['SYM','SYM.1'] and obj.adata.var.gene_ids.tolist()==['id1','id2']
    assert set(obj.adata.obs['sample_id'])=={'S1'}
    record=back.adata.uns['sctidy']['fastq_workflow']
    assert record['star_version']=='unknown' and record['extra_velocity_gene_count']==1
    assert record['extra_velocity_cell_count']==1 and record['velocity_matrix_scope']=='raw'
    assert not any(k in record for k in ('extra_raw_cells','extra_raw_genes'))
    assert all(p.read_bytes()==b for p,b in before.items())
    assert record['obs_barcode_suffix_added_cells']==0
    with pytest.raises(FileExistsError): sw.read_starsolo_velocity(root,sample_id='S1',output_h5ad=tmp_path/'result.h5ad')


def test_bare_starsolo_barcodes_get_cellranger_suffix(tmp_path):
    root=solo(tmp_path/'run')
    filtered=root/'Solo.out/Gene/filtered'; raw=root/'Solo.out/Velocyto/raw'
    (filtered/'barcodes.tsv').write_text('AAAC\nCCCG-2\n')
    (raw/'barcodes.tsv').write_text('CCCG-2\nextra\nAAAC\n')
    obj=sw.read_starsolo_velocity(root,sample_id='S1')
    assert obj.adata.obs_names.tolist()==['AAAC-1','CCCG-2']
    assert obj.adata.obs['original_barcode'].tolist()==['AAAC','CCCG-2']
    np.testing.assert_array_equal(obj.adata.layers['spliced'].toarray(),[[40,10],[30,20]])
    assert obj.adata.uns['sctidy']['fastq_workflow']['obs_barcode_suffix_added_cells']==1


@pytest.mark.parametrize('case',['missinggene','missingcell','duplicate','blank','shape','missinglayer','fraction','negative','nan','inf'])
def test_reader_rejects_invalid_inputs(tmp_path,case):
    root=solo(tmp_path/'run'); raw=root/'Solo.out/Velocyto/raw'
    if case=='missinggene': (raw/'features.tsv').write_text('other\tS\nextra\tS\nid1\tS\n')
    elif case=='missingcell': (raw/'barcodes.tsv').write_text('CCCG-2\nextra-1\nAAAC\n')
    elif case=='duplicate': (raw/'features.tsv').write_text('id1\tS\nid2\tS\nid1\tS\n')
    elif case=='blank': (raw/'barcodes.tsv').write_text('CCCG-2\n\nAAAC-1\n')
    elif case=='missinglayer': (raw/'ambiguous.mtx').unlink()
    elif case=='shape': write_matrix(raw/'spliced.mtx',[[1]])
    else:
        vals=np.zeros((3,3)); vals[0,0]={'fraction':1.5,'negative':-1,'nan':np.nan,'inf':np.inf}[case]
        write_matrix(raw/'spliced.mtx',vals)
    with pytest.raises(ValueError): sw.read_starsolo_velocity(root,sample_id='S1')


def test_filtered_velocity_preferred_and_protocol_unknown(tmp_path):
    root=solo(tmp_path/'run'); raw=root/'Solo.out/Velocyto/raw'
    filtered=root/'Solo.out/Velocyto/filtered'; filtered.mkdir()
    (filtered/'features.tsv').write_text('id1\tS\nid2\tS\n')
    (filtered/'barcodes.tsv').write_text('AAAC-1\nCCCG-2\n')
    for name in ('spliced','unspliced','ambiguous'):
        write_matrix(filtered/(name+'.mtx'),[[1,0],[0,2]])
    obj=sw.read_starsolo_velocity(root,sample_id='S1')
    record=obj.adata.uns['sctidy']['fastq_workflow']
    assert record['velocity_matrix_scope']=='filtered'
    assert record['protocol']=='unknown' and 'observed_umi_length' not in record
    np.testing.assert_array_equal(obj.adata.layers['spliced'].toarray(),[[1,0],[0,2]])


def test_broken_filtered_velocity_does_not_fallback(tmp_path):
    root=solo(tmp_path/'run'); (root/'Solo.out/Velocyto/filtered').mkdir()
    with pytest.raises((ValueError,FileNotFoundError)):
        sw.read_starsolo_velocity(root,sample_id='S1')


def test_zero_layers_and_log_version(tmp_path,monkeypatch):
    root=solo(tmp_path/'run'); raw=root/'Solo.out/Velocyto/raw'
    for k in ('spliced','unspliced','ambiguous'): write_matrix(raw/(k+'.mtx'),np.zeros((3,3)))
    (root/'Log.out').write_text('STAR version=2.7.11b\nCommand Line: STAR --soloUMIlen 12 --soloStrand Forward\n')
    monkeypatch.setattr(sw.subprocess,'run',lambda *a,**k:pytest.fail('reader called subprocess'))
    obj=sw.read_starsolo_velocity(root,sample_id='S1')
    assert obj.adata.layers['spliced'].nnz==0
    record=obj.adata.uns['sctidy']['fastq_workflow']
    assert record['star_version']=='2.7.11b' and record['protocol']=='unknown'
    assert record['observed_umi_length']==12


def test_plan_no_tools_no_writes_and_exact_pairing(tmp_path,monkeypatch):
    fq,ref,g,w=inputs(tmp_path); out=tmp_path/'out'
    monkeypatch.setattr(sw.shutil,'which',lambda *a:pytest.fail('dry-run probed tools'))
    p=fw.fastq_to_object('S1',fq,None,out,backend='starsolo',starsolo_genome_dir=g,starsolo_whitelist=w,starsolo_chemistry='10x_3prime_v3',memory_gb=64)
    a=p['steps'][0]['argv']; r=a.index('--readFilesIn')
    assert all('_R2_' in f for f in a[r+1].split(',')) and all('_R1_' in f for f in a[r+2].split(','))
    assert a[a.index('--soloUMIlen')+1]=='12' and a[a.index('--limitBAMsortRAM')+1]==str(4*1024**3)
    assert not out.exists()
    (fq/'S10_S1_L001_R1_001.fastq.gz').touch()
    sw.plan_starsolo_workflow('S1',fq,g,w,out,chemistry='10x_3prime_v2')
    (fq/'S1_S1_L001_R1_001.fastq').touch()
    with pytest.raises(ValueError,match='duplicate'): sw.plan_starsolo_workflow('S1',fq,g,w,out,chemistry='10x_3prime_v2')


@pytest.mark.parametrize('kwargs',[{}, {'chemistry':'10x_5prime'}, {'chemistry':'auto'}, {'chemistry':'10x_3prime_v2','strand':'auto'}, {'chemistry':'10x_3prime_v2','bam_sort_memory_gb':33}, {'chemistry':'10x_3prime_v2','n_jobs':False}])
def test_explicit_parameters(tmp_path,kwargs):
    fq,ref,g,w=inputs(tmp_path)
    with pytest.raises(ValueError): sw.plan_starsolo_workflow('S1',fq,g,w,tmp_path/'out',memory_gb=64,**kwargs)


def test_lane_compression_index_budget(tmp_path):
    fq,ref,g,w=inputs(tmp_path)
    def plan(**kw): return sw.plan_starsolo_workflow('S1',fq,g,w,tmp_path/'out',chemistry='10x_3prime_v2',memory_gb=64,**kw)
    (fq/'S1_S1_L002_R2_001.fastq.gz').unlink()
    with pytest.raises(ValueError,match='paired'): plan()
    (fq/'S1_S1_L002_R2_001.fastq').touch()
    with pytest.raises(ValueError,match='mixed'): plan()
    (fq/'S1_S1_L002_R2_001.fastq').rename(fq/'S1_S1_L002_R2_001.fastq.gz')
    with (g/'SA').open('wb') as f: f.truncate(64*1024**3)
    with pytest.raises(ValueError,match='not RSS'): plan()


def test_both_preflight_tools_and_save_conflicts(tmp_path,monkeypatch):
    fq,ref,g,w=inputs(tmp_path); out=tmp_path/'out'
    kw=dict(memory_gb=64,backend='both',starsolo_genome_dir=g,starsolo_whitelist=w,starsolo_chemistry='10x_3prime_v2')
    monkeypatch.setattr(fw.shutil,'which',lambda t:None if t=='STAR' else sys.executable)
    monkeypatch.setattr(fw.subprocess,'run',lambda *a,**k:pytest.fail('count started'))
    with pytest.raises(FileNotFoundError): fw.fastq_to_object('S1',fq,ref,out,run=True,**kw)
    assert not out.exists()
    for dest in (tmp_path/'one.h5ad', {'cellranger':tmp_path/'a.h5ad'}, {'cellranger':tmp_path/'a.h5ad','starsolo':tmp_path/'a.h5ad'},
                 {'velocyto':tmp_path/'a.h5ad','starsolo':tmp_path/'b.h5ad'}):
        with pytest.raises(ValueError): fw.fastq_to_object('S1',fq,ref,out,output_h5ad=dest,**kw)
    (tmp_path/'exists.h5ad').touch()
    with pytest.raises(FileExistsError): fw.fastq_to_object('S1',fq,ref,out,output_h5ad={'cellranger':tmp_path/'new.h5ad','starsolo':tmp_path/'exists.h5ad'},run=True,**kw)
    assert not out.exists()


@pytest.mark.parametrize('fail',[False,True])
def test_both_three_commands_real_readers_and_partial_failure(tmp_path,monkeypatch,fail):
    fq,ref,g,w=inputs(tmp_path); fixtures=tmp_path/'fixtures'; fixtures.mkdir()
    original=synthetic_cellranger(fixtures); target=tmp_path/'out/cellranger/S1'; seen=[]
    def execute(argv,**kw):
        seen.append(argv)
        assert kw['shell'] is False and kw['env']['OMP_NUM_THREADS']=='1'
        if argv[1]=='count':
            shutil.copytree(original,target); (target/'outs/possorted_genome_bam.bam').touch()
            write_10x_h5(target/'outs/filtered_feature_bc_matrix.h5')
            with gzip.open(target/'outs/filtered_feature_bc_matrix/barcodes.tsv.gz','wt') as f: f.write('AAAC-1\nCCCG-2\n')
        elif argv[1] in ('quickcheck','index','idxstats'):
            if fail and argv[1]=='quickcheck': return SimpleNamespace(returncode=1)
            if argv[1]=='index': Path(argv[-1]).write_bytes(b'BAI')
        else:
            if fail: return SimpleNamespace(returncode=1)
            solo(Path(argv[argv.index('--outFileNamePrefix')+1]))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(fw.shutil,'which',lambda t:sys.executable)
    monkeypatch.setattr(fw.subprocess,'run',execute)
    saves={'cellranger':tmp_path/'cr.h5ad','starsolo':tmp_path/'solo.h5ad'}
    kw=dict(memory_gb=64,backend='both',starsolo_genome_dir=g,starsolo_whitelist=w,starsolo_chemistry='10x_3prime_v2',output_h5ad=saves,run=True)
    if fail:
        with pytest.raises(RuntimeError,match="starsolo failed; completed backends=\\['cellranger'\\].*no rollback"):
            fw.fastq_to_object('S1',fq,ref,tmp_path/'out',**kw)
        assert saves['cellranger'].is_file() and not saves['starsolo'].exists()
        assert (target/'outs/possorted_genome_bam.bam').is_file()
    else:
        result=fw.fastq_to_object('S1',fq,ref,tmp_path/'out',**kw)
        from sctidy.io.object_io import read_sc_object
        assert set(result)=={'cellranger','starsolo'}
        for name in result:
            back=read_sc_object(saves[name]); back.validate(strict=True)
            assert back.adata.uns['sctidy']['fastq_workflow']['backend']==name
        assert result['cellranger'].adata.X[0,0]==7 and result['starsolo'].adata.X[0,0]==2
        assert set(result['cellranger'].adata.layers)=={'counts'}
        assert set(result['starsolo'].adata.layers)=={'counts','spliced','unspliced','ambiguous'}
        assert result['starsolo'].adata.layers['spliced'][0,0]==40
    assert [argv[1] for argv in seen[:1]]==['count'] and not any('run10x' in argv for argv in seen)
    assert len(seen)==(2 if fail else 5)
    if not fail: assert [argv[1] for argv in seen[-3:]] == ['quickcheck', 'index', 'idxstats']


def test_starsolo_ignores_index_reads(tmp_path):
    fq,ref,g,w=inputs(tmp_path)
    for lane in ('001','002'): (fq/f'S1_S1_L{lane}_I1_001.fastq.gz').write_bytes(b'')
    p=sw.plan_starsolo_workflow('S1',fq,g,w,tmp_path/'out',chemistry='10x_3prime_v3',memory_gb=64)
    a=p['steps'][0]['argv']; r=a.index('--readFilesIn')
    files=a[r+1].split(',')+a[r+2].split(',')
    assert len(files)==4 and not any('_I1_' in f for f in files)


def test_starsolo_and_samtools_get_minimal_env(tmp_path,monkeypatch):
    """STAR and samtools run with the allowlisted environment and threads pinned to 1; no log redaction."""
    from sctidy._utils import vendor_env as ve
    fake='sctidy-fake-secret-value-0451'
    monkeypatch.setenv('SCTIDY_TEST_API_KEY',fake); monkeypatch.setenv('SCTIDY_TEST_UNLISTED','synthetic')
    monkeypatch.setenv('MRO_SCTIDY_TEST','martian-only'); monkeypatch.setenv('OPENBLAS_NUM_THREADS','5')
    fq,ref,g,w=inputs(tmp_path); envs=[]
    def execute(argv,**kw):
        envs.append(dict(kw['env']))
        if '--outFileNamePrefix' in argv: solo(Path(argv[argv.index('--outFileNamePrefix')+1]))
        elif argv[1]=='index': Path(argv[-1]).write_bytes(b'BAI')
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(sw.shutil,'which',lambda t:sys.executable)
    monkeypatch.setattr(sw.subprocess,'run',execute)
    p=sw.run_starsolo('S1',fq,g,w,tmp_path/'out',chemistry='10x_3prime_v3',memory_gb=64,run=True)
    assert len(envs)==4 and all(e==envs[0] for e in envs)
    allowed=set(ve.BASE_NAMES)|set(ve.THREAD_NAMES)
    assert all(k in allowed or k.startswith('LC_') for k in envs[0]) and 'PATH' in envs[0]
    assert all(envs[0][k]=='1' for k in ve.THREAD_NAMES)
    assert not {'SCTIDY_TEST_API_KEY','SCTIDY_TEST_UNLISTED','MRO_SCTIDY_TEST'}&set(envs[0])
    assert 'log_redaction' not in p


def test_comma_in_a_fastq_path_is_rejected(tmp_path):
    # STAR separates the files of one mate in --readFilesIn by ','.
    fq,ref,g,w=inputs(tmp_path)
    moved=tmp_path/'run 1,lane2'; shutil.copytree(fq,moved)
    with pytest.raises(ValueError,match='must not contain ","'):
        sw.plan_starsolo_workflow('S1',moved,g,w,tmp_path/'out',chemistry='10x_3prime_v2')
