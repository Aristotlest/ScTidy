"""Linear dry-run example; no real data, external tool, or alignment is executed."""
from pathlib import Path
import sys
import tempfile
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sctidy.fastq.spatial_fastq import run_visium_workflow, run_visium_hd_workflow, run_stereoseq_workflow

with tempfile.TemporaryDirectory(prefix='sctidy-spatial-plan-') as directory:
    root = Path(directory)
    fastqs = root / 'synthetic fastqs'
    fastqs.mkdir()
    for lane in (1, 2):
        for read in (1, 2):
            (fastqs / f'toy_S1_L{lane:03d}_R{read}_001.fastq.gz').touch()
    reference = root / 'synthetic_reference'
    reference.mkdir()
    image = root / 'synthetic.tif'
    image.touch()
    cyta = root / 'synthetic_cytassist.tif'
    cyta.touch()
    probe = root / 'synthetic_probes.csv'
    probe.touch()
    visium = run_visium_workflow('toy', fastqs, root / 'visium_output',
        transcriptome=reference, slide='V10J25-015', area='A1', image=image, run=False)
    hd = run_visium_hd_workflow('toy', fastqs, root / 'hd_output',
        transcriptome=reference, slide='H1-EXAMPLE', area='A1', image=image,
        cytaimage=cyta, probe_set=probe, bin_size=8, run=False)
    print('SYNTHETIC PLANS ONLY; no execution:', visium['steps'], hd['steps'])
    assert not (root / 'visium_output').exists()
    assert not (root / 'hd_output').exists()

    # Synthetic placeholders for planning only, not usable vendor resources.
    # SAW 8.3 `saw count`: explicit chip SN/mask, R1/R2 lists, kit and sequencing type.
    stereo_ref = root / 'stereo_reference'
    (stereo_ref / 'STAR').mkdir(parents=True)
    (stereo_ref / 'STAR' / 'Genome').touch()
    mask = root / 'SYNTH00001_A1.barcodeToPos.h5'
    mask.touch()
    r1, r2 = [], []
    for lane in (1, 2):
        for read, paths in ((1, r1), (2, r2)):
            path = root / f'TOYFLOWCELL_L0{lane}_read_{read}.fq.gz'
            path.touch()
            paths.append(path)
    stereo = run_stereoseq_workflow('selected_sample', root / 'stereo_output',
        saw='saw', chip_sn='SYNTH00001_A1', chip_mask=mask, fastq_r1=r1, fastq_r2=r2,
        kit_version='Stereo-seq T FF V1.2', sequencing_type='PE100_50+100',
        organism='mouse', tissue='brain', reference=stereo_ref,
        n_jobs=8, memory_gb=160,  # --memory is SAW's Snakemake mem_gb pool; >= 70 required
        bin_size=50, run=False)
    assert len(stereo['steps']) == 1 and not (root / 'stereo_output').exists()
    print('STEREO SYNTHETIC PLAN ONLY:', stereo['steps'][0]['argv'])
    print('GEF to be read after execution:', stereo['native_gef'])
