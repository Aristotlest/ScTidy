"""Synthetic planning only: no vendor executables or actual machine RAM."""
import json
import pytest
from sctidy.fastq import resources as fr
from sctidy.fastq import omics_workflow as fw
from sctidy.fastq import starsolo_workflow as sw
from tests.fastq.test_fastq_workflow import setup_paths
from tests.io.test_starsolo_workflow import inputs


@pytest.mark.parametrize('total,budget,cores,tier,capped', [
    (29.5,21,4,'32 GB class',False),(31.3,23,4,'32 GB class',False),(32,24,4,'32 GB class',False),
    (48,24,4,'32 GB class',True),(62.5,54,8,'64 GB class (auto ceiling)',False),
    (64,56,8,'64 GB class (auto ceiling)',False),(256,56,8,'64 GB class (auto ceiling)',True)])
def test_auto_tiers(total,budget,cores,tier,capped,monkeypatch):
    monkeypatch.setattr(fr,'_available_cpus',lambda:cores)
    r=fr.resolve_fastq_resources(total_memory_gb=total)
    assert (r['memory_gb'],r['n_jobs'],r['reserved_memory_gb'],r['tier'])==(budget,cores,8.0,tier)
    assert r['max_concurrent_samples']==1 and r['create_bam'] is True
    assert r['mode']=='auto' and r['available_memory_gb']==total-8
    assert ('Auto budget capped at the' in r['reason'])==capped
    json.dumps(r,allow_nan=False)


def test_auto_tier_constants_and_cores_ceiling(monkeypatch):
    assert fr.MIN_FASTQ_TOTAL_MEMORY_GB==28.0 and fr.FASTQ_TIER_64_MIN_GB==56.0
    assert fr.FASTQ_TIER_BUDGET_CAP_GB=={32:24,64:56} and fr.MIN_FASTQ_MEMORY_BUDGET_GB==20
    monkeypatch.setattr(fr,'_available_cpus',lambda:64)
    r=fr.resolve_fastq_resources(total_memory_gb=256)
    assert (r['memory_gb'],r['n_jobs'])==(56,8)
    assert 'Auto budget and n_jobs capped at the 64 GB tier; set memory_gb/n_jobs explicitly' in r['reason']


@pytest.mark.parametrize('total', [16,24,27.9])
def test_auto_refuses_hosts_below_32gb(total,monkeypatch):
    monkeypatch.setattr(fr,'_physical_memory_gb',lambda:total)
    for kwargs in ({'total_memory_gb':total},{}):
        with pytest.raises(ValueError,match='at least 32 GB RAM') as err:
            fr.resolve_fastq_resources(**kwargs)
        text=str(err.value)
        assert f'detected {total:.1f} GiB' in text and 'import the count matrices' in text
        assert 'total_memory_gb' in text and 'explicit memory_gb' in text


def test_injected_total_overrides_small_host(monkeypatch):
    monkeypatch.setattr(fr,'_physical_memory_gb',lambda:pytest.fail('host probe'))
    monkeypatch.setattr(fr,'_available_cpus',lambda:16)
    r=fr.resolve_fastq_resources(total_memory_gb=64)
    assert (r['memory_gb'],r['n_jobs'],r['total_memory_gb'])==(56,8,64.0)


def test_manual_minimum_and_no_upper_cap(monkeypatch):
    monkeypatch.setattr(fr,'_physical_memory_gb',lambda:pytest.fail('host probe'))
    for value in (16,19.9):
        with pytest.raises(ValueError,match='below the 20 GB minimum') as err:
            fr.resolve_fastq_resources(memory_gb=value)
        assert 'at least 32 GB RAM' in str(err.value) and 'import the count matrices' in str(err.value)
    assert fr.resolve_fastq_resources(memory_gb=20)['memory_gb']==20
    r=fr.resolve_fastq_resources(memory_gb=112,n_jobs=16)
    assert (r['memory_gb'],r['n_jobs'],r['mode'])==(112,16,'manual')


def test_cpu_cap_on_64gb_host(monkeypatch):
    monkeypatch.setattr(fr,'_available_cpus',lambda:2)
    r=fr.resolve_fastq_resources(total_memory_gb=64)
    assert (r['n_jobs'],r['memory_gb'])==(2,56) and 'capped at 2 available CPUs' in r['reason']


def test_manual_no_probe_and_fractional_cap(monkeypatch):
    monkeypatch.setattr(fr,'_physical_memory_gb',lambda:pytest.fail('host probe'))
    r=fr.resolve_fastq_resources(memory_gb=20.9,total_memory_gb=1)
    assert r['memory_gb']==20 and r['mode']=='manual' and r['total_memory_gb'] is None
    assert r['create_bam'] is True
    r=fr.resolve_fastq_resources(memory_gb=20,n_jobs=1)
    assert r['n_jobs']==1 and not {'samtools_threads','samtools_memory_mb'} & set(r)
    for name in ('samtools_threads','samtools_memory_mb'):
        with pytest.raises(TypeError,match=name): fr.resolve_fastq_resources(memory_gb=20,**{name:1})


@pytest.mark.parametrize('kwargs', [dict(memory_gb=x) for x in [True,False,0,-1,float('nan'),float('inf'),'32',3.9,16,19.9]] + [
    dict(total_memory_gb=0),dict(total_memory_gb=7.9),dict(total_memory_gb=16),dict(total_memory_gb=24),dict(n_jobs=True),dict(n_jobs=1.5),
    dict(bam_sort_memory_gb=float('nan')),dict(memory_gb=20,bam_sort_memory_gb=10.5),dict(reference_index_bytes=-1)])
def test_invalid(kwargs):
    with pytest.raises(ValueError): fr.resolve_fastq_resources(**({'total_memory_gb':32}|kwargs))


@pytest.mark.parametrize('total', [29.5,32,64,256])
def test_plans_consistent(tmp_path,monkeypatch,total):
    monkeypatch.setattr(fr,'_physical_memory_gb',lambda:pytest.fail('host probe'))
    fq,ref,g,w=inputs(tmp_path)
    p=fw.plan_cellranger_workflow('S1',fq,ref,tmp_path/'cr',total_memory_gb=total)
    q=sw.plan_starsolo_workflow('S1',fq,g,w,tmp_path/'solo',chemistry='10x_3prime_v3',total_memory_gb=total)
    assert p['memory_gb']==q['memory_gb'] and p['n_jobs']==q['n_jobs']
    assert [s['stage'] for s in p['steps']]==['cellranger_count'] and len(q['steps'])==4
    assert 'velocity_enabled' not in p and 'samtools_threads' not in p
    assert p['create_bam'] is q['create_bam'] is True
    a=p['steps'][0]['argv']; b=q['steps'][0]['argv']
    assert a[a.index('--localmem')+1]==str(p['memory_gb'])
    assert a[a.index('--localcores')+1]==str(p['n_jobs'])
    assert a[a.index('--create-bam')+1]=='true'
    assert b[b.index('--runThreadN')+1]==str(q['n_jobs'])
    assert b[b.index('--outSAMtype')+1:b.index('--outSAMtype')+3]==['BAM','SortedByCoordinate']
    assert '--limitBAMsortRAM' in b
    assert [s['stage'] for s in q['steps'][1:]]==['bam_quickcheck','bam_index','bam_index_verify']
    assert p['resources']['max_concurrent_samples']==q['resources']['max_concurrent_samples']==1
    assert not (tmp_path/'cr').exists()


def test_explicit_legacy_contract(tmp_path):
    fq,ref,g,w=inputs(tmp_path)
    p=fw.plan_cellranger_workflow('S1',fq,ref,tmp_path/'cr',n_jobs=2,memory_gb=64)
    q=sw.plan_starsolo_workflow('S1',fq,g,w,tmp_path/'solo',chemistry='10x_3prime_v2',n_jobs=2,memory_gb=64,bam_sort_memory_gb=4)
    assert p['create_bam'] and q['create_bam'] and len(p['steps'])==1 and len(q['steps'])==4
    a=p['steps'][0]['argv']; b=q['steps'][0]['argv']
    assert a[a.index('--localcores')+1]=='2' and a[a.index('--localmem')+1]=='64'
    assert b[b.index('--limitBAMsortRAM')+1]==str(4*1024**3)
    # samtools budgets belonged only to the removed velocyto step.
    with pytest.raises(TypeError,match='samtools_threads'): fw.plan_cellranger_workflow('S1',fq,ref,tmp_path/'bad',memory_gb=20,n_jobs=1,samtools_threads=2)


def test_reference_and_bam_budget(tmp_path):
    fq,ref,g,w=inputs(tmp_path)
    (ref/'star').mkdir()
    for root in (ref/'star',g):
        with (root/'SA').open('wb') as stream: stream.truncate(23*1024**3)
    with pytest.raises(ValueError,match='not RSS'):
        fw.plan_cellranger_workflow('S1',fq,ref,tmp_path/'cr',total_memory_gb=32)
    with pytest.raises(ValueError,match='not RSS'):
        sw.plan_starsolo_workflow('S1',fq,g,w,tmp_path/'solo',chemistry='10x_3prime_v2',total_memory_gb=32)


def test_auto_starsolo_execution_requires_samtools(tmp_path,monkeypatch):
    import sys
    fq,ref,g,w=inputs(tmp_path)
    monkeypatch.setattr(sw.shutil,'which',lambda tool: None if tool=='samtools' else sys.executable)
    monkeypatch.setattr(sw.subprocess,'run',lambda *a,**k: pytest.fail('must preflight before STAR'))
    with pytest.raises(FileNotFoundError,match='samtools'):
        sw.run_starsolo('S1',fq,g,w,tmp_path/'out',chemistry='10x_3prime_v3',total_memory_gb=32,run=True)
    assert not (tmp_path/'out').exists()


@pytest.mark.parametrize('mode', ['auto','manual'])
@pytest.mark.parametrize('failure', [None,'missing_bam','quickcheck','index','idxstats'])
def test_starsolo_mandatory_bam_stages(tmp_path,monkeypatch,mode,failure):
    from pathlib import Path
    from types import SimpleNamespace
    import sys
    from tests.io.test_starsolo_workflow import solo
    fq,ref,g,w=inputs(tmp_path)
    seen=[]
    def execute(argv,**kwargs):
        if '--outSAMtype' in argv:
            assert argv[argv.index('--outSAMtype')+1:argv.index('--outSAMtype')+3]==['BAM','SortedByCoordinate']
            root=Path(argv[argv.index('--outFileNamePrefix')+1]); solo(root)
            if failure=='missing_bam': (root/'Aligned.sortedByCoord.out.bam').unlink()
            seen.append('STAR')
        else:
            seen.append(argv[1])
            if failure==argv[1]: return SimpleNamespace(returncode=9)
            if argv[1]=='index': Path(argv[-1]).write_bytes(b'SYNTHETIC BAI')
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(sw.shutil,'which',lambda tool:sys.executable)
    monkeypatch.setattr(sw.subprocess,'run',execute)
    kwargs={'total_memory_gb':32} if mode=='auto' else {'memory_gb':24}
    def run():
        return sw.run_starsolo('S1',fq,g,w,tmp_path/'out',chemistry='10x_3prime_v3',run=True,**kwargs)
    if failure:
        with pytest.raises(RuntimeError): run()
        assert (tmp_path/'out/S1').exists()
        if failure!='missing_bam': assert (tmp_path/'out/S1/Aligned.sortedByCoord.out.bam').is_file()
    else:
        p=run()
        assert seen==['STAR','quickcheck','index','idxstats']
        assert p['resources']['mode']==mode and p['create_bam'] is True
        assert Path(p['bai']).is_file()


@pytest.mark.parametrize('value', [None, False, True, 'false'])
def test_removed_public_parameter(tmp_path, value):
    import inspect
    from sctidy.fastq import spatial_fastq as sf
    from tests.fastq.test_spatial_fastq import inputs as space_inputs
    from tests.fastq.test_omics_fastq import prepare
    fq,ref,g,w=inputs(tmp_path)
    calls = [
        (fr.resolve_fastq_resources, (), {}),
        (fw.plan_cellranger_workflow, ('S1',fq,ref,tmp_path/'cr'), {}),
        (fw.run_cellranger_workflow, ('S1',fq,ref,tmp_path/'cr'), {}),
        (fw.fastq_to_object, ('S1',fq,ref,tmp_path/'cr'), {}),
        (fw.fastq_to_h5ad, ('S1',fq,ref,tmp_path/'cr'), {'output_h5ad':tmp_path/'x.h5ad'}),
        (sw.plan_starsolo_workflow, ('S1',fq,g,w,tmp_path/'solo'), {'chemistry':'10x_3prime_v3'}),
        (sw.run_starsolo, ('S1',fq,g,w,tmp_path/'solo'), {'chemistry':'10x_3prime_v3'}),
    ]
    space_root=tmp_path/'space'; space_root.mkdir(); kw=space_inputs(space_root)
    hdkw={**kw,'probe_set':kw['image'],'cytaimage':kw['image'],'bin_size':8}
    calls += [(sf.plan_visium_workflow, (), kw), (sf.run_visium_workflow, (), kw),
              (sf.plan_visium_hd_workflow, (), hdkw), (sf.run_visium_hd_workflow, (), hdkw)]
    for fn,args,kwargs in calls:
        assert 'create_bam' not in inspect.signature(fn).parameters
        with pytest.raises(TypeError,match='create_bam'):
            fn(*args,**kwargs,create_bam=value)
    for platform in ('10x_chromium','visium','visium_hd','stereoseq'):
        root=tmp_path/platform; root.mkdir()
        with pytest.raises(TypeError,match='create_bam'):
            fw.run_omics_workflow(platform=platform,**prepare(root,platform),create_bam=value)


@pytest.mark.parametrize('total', [29.5,32,48,64,256])
def test_reference_requires_bam_sort_in_all_tiers(total):
    budget=fr.resolve_fastq_resources(total_memory_gb=total)['memory_gb']
    sort=min(4,budget/4)
    index_bytes=int((budget-sort-2)*1024**3)
    with pytest.raises(ValueError,match='BAM sorting'):
        fr.resolve_fastq_resources(total_memory_gb=total,reference_index_bytes=index_bytes)


def test_forged_false_cannot_skip_cellranger_bam(tmp_path,monkeypatch):
    from pathlib import Path
    fq,ref=setup_paths(tmp_path)
    plan=fw.plan_cellranger_workflow('S1',fq,ref,tmp_path/'out',total_memory_gb=32)
    plan['create_bam']=False
    plan['resources']['create_bam']=False
    seen=[]
    monkeypatch.setattr(fw.shutil,'which',lambda tool:'/usr/bin/true')
    def count(*args,**kwargs):
        result=fw.plan_cellranger_workflow(*args,**{k:v for k,v in kwargs.items() if k!='run'})
        assert result['steps'][0]['argv'][result['steps'][0]['argv'].index('--create-bam')+1]=='true'
        seen.append('count')
        return result
    monkeypatch.setattr(fw,'run_cellranger_workflow',count)
    done=fw.execute_cellranger_workflow(plan,run=True)
    assert seen==['count']
    assert done['create_bam'] is done['resources']['create_bam'] is True
    assert [s['stage'] for s in done['steps']]==['cellranger_count']
    assert not Path(plan['output_dir']).exists()


def test_forged_bam_free_argv_rejected(tmp_path,monkeypatch):
    fq,ref=setup_paths(tmp_path)
    plan=fw.plan_cellranger_workflow('S1',fq,ref,tmp_path/'out',total_memory_gb=32)
    argv=plan['steps'][0]['argv']; argv[argv.index('--create-bam')+1]='false'
    plan['create_bam']=False
    monkeypatch.setattr(fw.subprocess,'run',lambda *a,**k:pytest.fail('forged plan executed'))
    with pytest.raises(ValueError,match='canonical'):
        fw.execute_cellranger_workflow(plan,run=True)


def test_physical_reader_injection_and_failure(monkeypatch):
    reader = fr._physical_memory_gb
    monkeypatch.setattr(fr,'_physical_memory_gb',lambda:32)
    assert fr.resolve_fastq_resources()['memory_gb']==24
    monkeypatch.setattr(fr.sys,'platform','unsupported')
    with pytest.raises(RuntimeError,match='explicit memory_gb'): reader()


@pytest.mark.parametrize('cpus,total,cores', [(2,32,2),(16,32,4),(1,64,1),(None,32,4),(3,64,3)])
def test_default_cores_capped_at_available_cpus(monkeypatch,cpus,total,cores):
    monkeypatch.setattr(fr,'_available_cpus',lambda:cpus)
    r=fr.resolve_fastq_resources(total_memory_gb=total)
    assert r['n_jobs']==cores and r['available_cpus']==cpus
    assert ('available CPUs' in r['reason'])==(cpus is not None and cpus<{32:4,64:8}[total])
    json.dumps(r,allow_nan=False)


def test_explicit_cores_not_capped_and_manual_default_capped(monkeypatch):
    monkeypatch.setattr(fr,'_available_cpus',lambda:2)
    r=fr.resolve_fastq_resources(total_memory_gb=64,n_jobs=6)
    assert r['n_jobs']==6 and 'capped at' not in r['reason']
    monkeypatch.setattr(fr,'_available_cpus',lambda:1)
    assert fr.resolve_fastq_resources(memory_gb=20)['n_jobs']==1
    monkeypatch.setattr(fr,'_available_cpus',lambda:None)
    assert fr.resolve_fastq_resources(memory_gb=20)['n_jobs']==2


def test_cpu_probe_prefers_affinity(monkeypatch):
    monkeypatch.setattr(fr.os,'sched_getaffinity',lambda pid:{0,1,2},raising=False)
    monkeypatch.setattr(fr.os,'cpu_count',lambda:64)
    assert fr._available_cpus()==3
    def missing(pid): raise OSError('no affinity')
    monkeypatch.setattr(fr.os,'sched_getaffinity',missing)
    assert fr._available_cpus()==64
    monkeypatch.setattr(fr.os,'cpu_count',lambda:None)
    assert fr._available_cpus() is None


@pytest.mark.parametrize('hd', [False, True])
def test_space_ranger_resources(tmp_path,monkeypatch,hd):
    from sctidy.fastq import spatial_fastq as sf
    from tests.fastq.test_spatial_fastq import inputs as space_inputs
    monkeypatch.setattr(fr,'_physical_memory_gb',lambda:pytest.fail('host probe'))
    monkeypatch.setattr(fr,'_available_cpus',lambda:16)
    kw=space_inputs(tmp_path)
    if hd:
        probe=tmp_path/'probe.csv'; probe.touch()
        kw.update(probe_set=probe,cytaimage=kw['image'],bin_size=8)
    plan=sf.plan_visium_hd_workflow if hd else sf.plan_visium_workflow
    p=plan(**kw,total_memory_gb=32)
    a=p['steps'][0]['argv']
    assert a[a.index('--localcores'):a.index('--localcores')+4]==['--localcores','4','--localmem','24']
    assert (p['n_jobs'],p['memory_gb'])==(4,24) and p['resources']['mode']=='auto'
    assert p['resources']['n_jobs']==4 and p['resources']['memory_gb']==24
    q=plan(**kw,total_memory_gb=32,n_jobs=3,memory_gb=20)
    b=q['steps'][0]['argv']
    assert b[b.index('--localcores'):b.index('--localcores')+4]==['--localcores','3','--localmem','20']
    assert q['resources']['mode']=='manual'
    monkeypatch.setattr(fr,'_available_cpus',lambda:2)
    assert plan(**kw,total_memory_gb=32)['n_jobs']==2
    with pytest.raises(ValueError,match='n_jobs'): plan(**kw,n_jobs=True)
    # Execution rebuilds canonically; a resources record that disagrees is refused.
    forged=dict(p,resources=dict(p['resources'],memory_gb=99))
    monkeypatch.setattr(sf.shutil,'which',lambda tool:pytest.fail('forged plan executed'))
    with pytest.raises(ValueError,match='canonical'):
        sf.execute_visium_workflow(forged,platform='visium_hd' if hd else 'visium',run=True)
    assert not kw['output_dir'].exists()


def test_stereoseq_threads_follow_policy(tmp_path,monkeypatch):
    from sctidy.fastq import spatial_fastq as sf
    from tests.fastq.test_spatial_fastq import saw_inputs
    monkeypatch.setattr(fr,'_physical_memory_gb',lambda:pytest.fail('host probe'))
    monkeypatch.setattr(fr,'_available_cpus',lambda:16)
    kw=saw_inputs(tmp_path); kw.pop('n_jobs'); kw.pop('memory_gb')
    def flag(p,name): return next(x.split('=',1)[1] for x in p['steps'][0]['argv'] if x.startswith(name+'='))
    # SAW 8.3 --memory is a Snakemake mem_gb pool that must cover the 70 GB annotation rule;
    # the auto tiers (<=56 GB) can never satisfy it.
    for total in (32,64,512):
        with pytest.raises(ValueError,match='70'): sf.plan_stereoseq_workflow(**kw,total_memory_gb=total)
    with pytest.raises(ValueError,match='70'): sf.plan_stereoseq_workflow(**kw,memory_gb=69.9)
    p=sf.plan_stereoseq_workflow(**kw,memory_gb=70)
    assert flag(p,'--threads-num')=='2' and flag(p,'--memory')=='70' and p['n_jobs']==p['resources']['n_jobs']==2
    assert p['resources']['mode']=='manual' and p['memory_gb']==70
    q=sf.plan_stereoseq_workflow(**kw,n_jobs=6,memory_gb=160.7)
    assert flag(q,'--threads-num')=='6' and flag(q,'--memory')=='160' and q['memory_gb']==160
    monkeypatch.setattr(fr,'_available_cpus',lambda:1)
    assert flag(sf.plan_stereoseq_workflow(**kw,memory_gb=70),'--threads-num')=='1'
    with pytest.raises(ValueError): sf.plan_stereoseq_workflow(**kw,n_jobs=0,memory_gb=70)
    forged=dict(p,resources=dict(p['resources'],n_jobs=8))
    with pytest.raises(ValueError,match='canonical'): sf.execute_stereoseq_workflow(forged,run=True)
    forged=dict(p,resources=dict(p['resources'],memory_gb=200))
    with pytest.raises(ValueError,match='canonical'): sf.execute_stereoseq_workflow(forged,run=True)


def _renamed(plan, key, where):
    """A plan as written before the 2026-12-01 rename: n_jobs stored as ``key``."""
    old = dict(plan, resources=dict(plan['resources']))
    target = old if where == 'plan' else old['resources']
    target[key] = target.pop('n_jobs')
    return old


@pytest.mark.parametrize('where', ['plan', 'resources'])
def test_renamed_plan_fields_give_clear_error(tmp_path, monkeypatch, where):
    from sctidy.fastq import spatial_fastq as sf
    from tests.fastq.test_spatial_fastq import inputs as space_inputs, saw_inputs
    monkeypatch.setattr(fr, '_available_cpus', lambda: 16)
    fq, ref = setup_paths(tmp_path)
    cr = fw.plan_cellranger_workflow('S1', fq, ref, tmp_path / 'cr', n_jobs=2, memory_gb=20)
    monkeypatch.setattr(fw.shutil, 'which', lambda name: pytest.fail('old plan executed'))
    with pytest.raises(ValueError, match=r"plan records 'cores'.*plan_cellranger_workflow"):
        fw.execute_cellranger_workflow(_renamed(cr, 'cores', where), run=True)
    assert fw.execute_cellranger_workflow(_renamed(cr, 'cores', where)) is not None   # run=False: unchanged
    space = sf.plan_visium_workflow(**space_inputs(tmp_path), n_jobs=2, memory_gb=20)
    with pytest.raises(ValueError, match=r"'cores'.*plan_visium_workflow"):
        sf.execute_visium_workflow(_renamed(space, 'cores', where), platform='visium', run=True)
    saw = sf.plan_stereoseq_workflow(**saw_inputs(tmp_path))
    with pytest.raises(ValueError, match=r"'threads'.*plan_stereoseq_workflow"):
        sf.execute_stereoseq_workflow(_renamed(saw, 'threads', where), run=True)
