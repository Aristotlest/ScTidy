#!/usr/bin/env python3
"""Recompute a public report from saved attempts; never invoke scientific workers."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
from metrics import evaluate

DATASETS=['pbmc-1A-dm','pbmc-1B-dm','pbmc-1C-dm','pbmc-ch','hm-6k']
METHODS=['sctidy','scrublet','scdblfinder']
LABELS={'sctidy':'scTidy','scrublet':'Scrublet','scdblfinder':'R scDblFinder'}
COLORS={'sctidy':'#0072B2','scrublet':'#009E73','scdblfinder':'#D55E00'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read_records(p):
 return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip().startswith('{') and '"run_id"' in l]
def key(r):return r['run_id'],r['method']
def select_suite(attempts,log):
 expected=[(d,s,m) for d,s in [(d,42) for d in DATASETS]+[(d,s) for d in DATASETS if d!='pbmc-ch' for s in [17,2026]] for m in METHODS]
 if [(r['dataset'],r['seed'],r['method']) for r in log]!=expected:raise ValueError('suite log does not match prespecified script sequence')
 index={key(r):r for r in attempts}
 if len(index)!=len(attempts):raise ValueError('duplicate attempt keys')
 selected=[]
 for r in log:
  if key(r) not in index or index[key(r)]!=r:raise ValueError('suite log / runs.jsonl mismatch')
  selected.append(index[key(r)])
 return selected

def aligned_predictions(pred,ids):
 if pred.cell_id.duplicated().any() or set(pred.cell_id)!=set(ids) or len(ids)!=len(set(ids)):raise ValueError('prediction ID mismatch')
 p=pred.set_index('cell_id').loc[ids]
 if not p['class'].dropna().isin(['singlet','doublet']).all():raise ValueError('unexpected native class')
 return p

def table(df,cols):
 def val(x):
  if x is None or (isinstance(x,float) and np.isnan(x)):return 'NA'
  if isinstance(x,(float,np.floating)):return f'{x:.6f}'
  return str(x)
 return '| '+' | '.join(cols)+' |\n| '+' | '.join(['---']*len(cols))+' |\n'+'\n'.join('| '+' | '.join(val(row[c]) for c in cols)+' |' for _,row in df.iterrows())

def generate(a):
 out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
 for n in ['results','figures','provenance']:(out/n).mkdir(exist_ok=True)
 results=Path(a.results); attempts=read_records(results/'runs.jsonl');suite=select_suite(attempts,read_records(a.suite_log));selected={key(r) for r in suite}
 audit=json.loads(Path(a.audit).read_text());assert len(attempts)==audit['all_attempts']==45
 audited={key(r):r for r in audit['records']}; assert audit['method_sources_unchanged']
 snapshot=Path(a.snapshot);sm=json.loads((snapshot/'snapshot.json').read_text());assert len(sm['sources_sha256'])==25
 for n,h in sm['sources_sha256'].items():
  if sha(snapshot/n)!=h:raise ValueError('source hash changed: '+n)
 source_receipt={'frozen_at_utc':sm['frozen_at_utc'],'sources_sha256':sm['sources_sha256'],'algorithm_sources_verified_unchanged':True,'load_scope':'detector directly loaded from snapshot; helper imports used hash-identical checkout files, not an independently vendored dependency environment'}
 (out/'provenance/source-hashes.json').write_text(json.dumps(source_receipt,indent=2)+'\n')
 rows=[]; predictions={}; states=[]; checks=[]; inputs=[]
 for order,r in enumerate(attempts,1):
  state={k:r.get(k) for k in ['run_id','dataset','method','seed','status','returncode','wall_seconds','peak_rss_bytes','prediction_sha256','input_sha256']};state.update(attempt_order=order,scope='suite' if key(r) in selected else 'pilot_or_setup',score_success=False,threshold_success=False)
  if r['status']=='ok':
   pfile=results/r['run_id']/r['method']/'predictions.csv'; assert sha(pfile)==r['prediction_sha256']==audited[key(r)]['prediction_sha256']
   truth=json.loads((results/r['run_id']/'truth.private.json').read_text());ids=truth['cell_ids'];y=np.array(truth['truth']);p=aligned_predictions(pd.read_csv(pfile,dtype={'cell_id':str}),ids)
   met=evaluate(ids,y,p.score,p['class'])
   for k,v in met.items():
    old=r['metrics'].get(k)
    if old is not None and not np.isclose(v,old,atol=1e-12,rtol=1e-12):raise ValueError('metric mismatch: '+k)
   for k,v in audited[key(r)]['verified_metrics'].items():assert np.isclose(met[k],v,atol=1e-12)
   state.update(score_success=bool(np.isfinite(p.score).all()),threshold_success=bool(p['class'].isin(['singlet','doublet']).all()))
   predictions[key(r)]=(y,p)
   checks.append(dict(run_id=r['run_id'],method=r['method'],prediction_sha256=sha(pfile),scope=state['scope']))
   if key(r) in selected:
    assert met['coverage']==met['call_coverage']==1
    rows.append(dict(run_id=r['run_id'],dataset=r['dataset'],method=r['method'],seed=r['seed'],n_positive=int((y=='doublet').sum()),**met,wall_seconds=r['wall_seconds'],peak_rss_gib=r['peak_rss_bytes']/1024**3,prediction_sha256=sha(pfile),input_sha256=r['input_sha256']))
  else:
   err=(results/r['run_id']/r['method']/'stderr.log').read_text();assert "No module named 'xgboost'" in err;state['failure_reason']='Setup dependency search-path error: xgboost not found (not an algorithm or threshold failure)'
  states.append(state)
 assert len(rows)==39 and sum(s['status']=='ok' for s in states)==44
 df=pd.DataFrame(rows);primary=df[df.seed==42].copy();repeats=df[df.dataset!='pbmc-ch'].copy()
 for name,data in [('primary',primary),('repeat_seeds',repeats),('all_attempts',pd.DataFrame(states)),('prediction_checksums',pd.DataFrame(checks))]:data.to_csv(out/'results'/f'{name}.csv',index=False)
 pairs=[]
 for (d,s),g in df.groupby(['dataset','seed'],sort=False):
  sc=g[g.method=='sctidy'].iloc[0]
  for m in ['scdblfinder','scrublet']:
   b=g[g.method==m].iloc[0];sy,sp=predictions[(sc.run_id,'sctidy')];by,bp=predictions[(b.run_id,m)];assert np.array_equal(sy,by) and list(sp.index)==list(bp.index)
   common=np.isin(sy,['doublet','singlet'])&np.isfinite(sp.score)&np.isfinite(bp.score);yy=(sy[common]=='doublet').astype(int)
   pairs.append(dict(dataset=d,seed=s,baseline=m,n_common=int(common.sum()),common_prevalence=float(yy.mean()),sctidy_exclusive_scored=0,baseline_exclusive_scored=0,ap_difference=average_precision_score(yy,sp.score[common])-average_precision_score(yy,bp.score[common])))
 pair=pd.DataFrame(pairs);pair.to_csv(out/'results/paired_ap.csv',index=False)
 for d in DATASETS:
  src=Path(a.data)/d;meta=json.loads((src/'extract-metadata.json').read_text())
  inputs.append(dict(dataset=d,n_cells=meta['n_cells'],n_genes=meta['n_genes'],rds_sha256=meta['input_sha256'].split()[0],matrix_sha256=sha(src/'counts.genes_by_cells.mtx'),cell_ids_sha256=sha(src/'cell_ids.tsv'),gene_ids_sha256=sha(src/'gene_ids.tsv'),labels_sha256=sha(src/'labels.tsv'),label_alignment=meta['alignment']))
 pd.DataFrame(inputs).to_csv(out/'results/data_checksums.csv',index=False)
 selection=[{k:r[k] for k in ['run_id','dataset','method','seed']} for r in suite]
 (out/'provenance/suite-selection.json').write_text(json.dumps({'rule':'exact ordered 39 records from suite log matched to run_suite.sh sequence; no metric-based selection','records':selection,'suite_log_sha256':sha(a.suite_log),'runs_jsonl_sha256':sha(results/'runs.jsonl'),'independent_audit_sha256':sha(a.audit),'independent_audit_summary':{k:v for k,v in audit.items() if k!='records'}},indent=2)+'\n')
 plt.rcParams.update({'svg.hashsalt':'sctidy-benchmark-v1','svg.fonttype':'none','font.size':10})  # text kept as text: searchable SVG
 def save(fig,name):fig.savefig(out/'figures'/name,format='svg',metadata={'Date':None},bbox_inches='tight');plt.close(fig)
 fig,axes=plt.subplots(2,3,figsize=(15,8));
 for ax,d in zip(axes.flat,DATASETS):
  for m in METHODS:
   r=primary[(primary.dataset==d)&(primary.method==m)].iloc[0];y,p=predictions[(r.run_id,m)];v=np.isin(y,['doublet','singlet'])&np.isfinite(p.score);pr,re,_=precision_recall_curve(y[v]=='doublet',p.score[v]);ax.step(re,pr,where='post',color=COLORS[m],label=f'{LABELS[m]} AP={r.average_precision:.3f}')
  ax.axhline(r.prevalence,color='gray',linestyle=':',label='Reference prevalence');ax.set(title=d,xlabel='Recall',ylabel='Precision',xlim=(0,1),ylim=(0,1.03));ax.legend(fontsize=8)
 axes.flat[-1].axis('off');fig.suptitle('Seed 42: empirical precision–recall curves (AP is not trapezoidal PR area)');fig.tight_layout();save(fig,'pr_five_libraries.svg')
 fig,ax=plt.subplots(figsize=(10,5));x=np.arange(5)
 for i,m in enumerate(METHODS):ax.bar(x+(i-1)*.24,[primary[(primary.dataset==d)&(primary.method==m)].iloc[0].average_precision for d in DATASETS],.24,label=LABELS[m],color=COLORS[m])
 ax.set(xticks=x,xticklabels=DATASETS,ylabel='Average precision',ylim=(0,1.05),title='Seed 42: PBMC gains do not extend to the species mixture');ax.legend();save(fig,'ap_by_library.svg')
 fig,axes=plt.subplots(1,2,figsize=(13,5))
 for ax,col,label in zip(axes,['wall_seconds','peak_rss_gib'],['Wall seconds (log scale)','Observed peak RSS (GiB)']):
  for i,m in enumerate(METHODS):ax.bar(x+(i-1)*.24,[primary[(primary.dataset==d)&(primary.method==m)].iloc[0][col] for d in DATASETS],.24,label=LABELS[m],color=COLORS[m])
  ax.set(xticks=x,xticklabels=DATASETS,ylabel=label);ax.tick_params(axis='x',rotation=20)
  if col=='wall_seconds':ax.set_yscale('log')
 axes[0].legend();fig.suptitle('Seed 42: end-to-end worker costs, including startup');fig.tight_layout();save(fig,'resources.svg')
 fig,axes=plt.subplots(1,4,figsize=(15,4),sharey=True)
 ranges=[]
 for ax,d in zip(axes,[d for d in DATASETS if d!='pbmc-ch']):
  for m in METHODS:
   g=repeats[(repeats.dataset==d)&(repeats.method==m)].set_index('seed').loc[[42,17,2026]];ax.plot([0,1,2],g.average_precision,'o-',color=COLORS[m],label=LABELS[m]);ranges.append(dict(dataset=d,method=m,minimum_ap=g.average_precision.min(),maximum_ap=g.average_precision.max()))
  ax.set(title=d,xticks=[0,1,2],xticklabels=['42','17','2026'],xlabel='Seed',ylim=(0,1.03))
 axes[0].set_ylabel('Average precision');axes[-1].legend(fontsize=8);fig.tight_layout();save(fig,'repeat_seed_ap.svg')
 ranges=pd.DataFrame(ranges);ranges.to_csv(out/'results/repeat_ranges.csv',index=False)
 protocol_files=['PROTOCOL.original.md','PROTOCOL.md','PROTOCOL.amendment-001.json','PROTOCOL.amendment-002.md']
 protocol_receipt={n:sha(out/n) for n in protocol_files}
 protocol_receipt['initial_v1_recorded_sha256']='00011e54c4780ae984f41ee4d963da23458d27fe7961f5f7dd3031dbe9a2ec63'
 protocol_receipt['archival_limitation']='PROTOCOL.original.md is the amendment-001 version (recorded 13a101... in the original receipt), not initial v1 00011e...; initial hash retained but original bytes are not claimed to be recovered. On 2026-12-09 the project name was changed from ScTidy to scTidy in the three Markdown protocol files; the old-to-new hashes are in provenance/rename-2026-12-09-receipt.json.'
 protocol_receipt['rename_receipt']='provenance/rename-2026-12-09-receipt.json'
 (out/'provenance/protocol-hashes.json').write_text(json.dumps(protocol_receipt,indent=2)+'\n')
 write_report(out,primary,pair,ranges,pd.DataFrame(inputs))
 generated=[out/'VALIDATION_REPORT.md']+sorted((out/'results').glob('*.csv'))+sorted((out/'figures').glob('*.svg'))+sorted((out/'provenance').glob('*.json'))+[Path(__file__)]
 (out/'ARTIFACTS.sha256').write_text(''.join(f'{sha(p)}  {p.relative_to(out)}\n' for p in generated))
 print(f'Generated report: {len(primary)} primary rows, {len(repeats)} repeated-library rows, {len(states)} attempts; 39 suite records verified.')

def write_report(out,primary,pair,ranges,inputs):
 cohorts=primary[primary.method=='sctidy'][['dataset','n_cells','n_positive','prevalence','coverage','call_coverage']]
 main=primary[['dataset','method','average_precision','auroc','precision','recall','f1','call_fraction']]
 pres=pair[pair.seed==42][['dataset','baseline','n_common','common_prevalence','ap_difference']]
 resources=primary[['dataset','method','wall_seconds','peak_rss_gib']]
 text='''# Reproducible public benchmark: PBMC ranking gains, but a persistent species-mixture limitation

**Status: completed native-default end-to-end comparison; scTidy remains experimental.** This author-conducted comparison covers **five captured libraries from three study groups**, not five independent studies and not validation of all 16 source datasets. scTidy had higher seed-42 AP than both comparators on the four PBMC captures, but lower AP on hm-6k. On hm-6k, scTidy AP was **0.898269**, versus **0.999601** for R scDblFinder and **0.950828** for Scrublet; the disadvantage persisted at every tested seed (scTidy range **0.876494–0.921934**). This is a limitation, not evidence of universal qualification or R equivalence.

## Completed scope and audit trail

The prespecified suite comprises **39 method × library × seed records**: five libraries × three methods at primary seed 42, plus four smallest libraries × three methods × seeds 17 and 2026. All 39 had complete score and native-call coverage. The size-selected repeat libraries were PBMC A/B/C and hm-6k; pbmc-ch was not repeated. Seeds were not chosen by performance.

There were **45 total attempts: 44 successful and one setup failure**. The formal suite's ordered run IDs are matched exactly against the execution log and the `run_suite.sh` sequence, not selected by the highest AP or latest successful result. Six earlier pilot/setup attempts remain in [all_attempts.csv](results/all_attempts.csv), separate from the 39 suite rows. The first scTidy attempt failed because the isolated xgboost dependency directory was absent from the Python search path. It produced no predictions; this was not an algorithm/threshold failure. Its two baseline attempts succeeded. A complete pilot retry and the formal suite each reused the fixed settings; duplicate PBMC-A baseline prediction hashes are identical (also confirmed by the independent audit), and the successful scTidy pilot/suite hashes match. None is silently discarded or counted as a new independent capture.

Hermes independently checked all 44 successful per-cell prediction SHA256 values and ranking/classification metrics, all 39 unique prespecified combinations, complete score/call coverage, and unchanged hashes for 25 algorithm/project Python sources. The report generator rechecks prediction hashes, ID alignment, all successful metrics, the suite order, common-cell comparisons, and frozen sources. See [suite selection and audit receipt](provenance/suite-selection.json), [source hashes](provenance/source-hashes.json), [prediction checksums](results/prediction_checksums.csv), and [data checksums](results/data_checksums.csv). Raw matrices, cell IDs, truth tables, logs with local paths, and per-cell predictions are deliberately outside this repository.

## Inputs, reference labels, and cohort restrictions

| Capture | Study group / evidence | Reference assay |
|---|---|---|
| pbmc-1A-dm | Kang / GSE96583, GSM2560245, well A | Demuxlet cross-donor SNP labels |
| pbmc-1B-dm | Kang / GSE96583, GSM2560246, well B | Demuxlet cross-donor SNP labels |
| pbmc-1C-dm | Kang / GSE96583, GSM2560247, well C | Demuxlet cross-donor SNP labels |
| pbmc-ch | Stoeckius 2018, one pooled eight-donor capture | Cell hashing |
| hm-6k | Zheng/10x hgmm_6k v2.1.0, one species-mix capture | Cross-species labels |

A/B/C are separate wells from one study with overlapping donors, not independent studies. No cell-pooled headline or cell-level significance test is reported; label-assay strata remain visible. An overall equal-cell-weight pooled AP would answer a different question and is not provided. [manifest.json](manifest.json) accounts for all 16 RDS members; **11 remain excluded pending capture evidence**, not performance. HEK-HMEC barcode suffixes `-1`/`-2` suggest multiple captures and must not be merged without evidence. HMEC-orig and HMEC-rep are related (the latter a technical replicate), not independent studies.

The supplied preprocessed Xi & Li RDS counts are used without added dataset-specific QC or downsampling. Xi removed genes/droplets without reads; hm-6k maps mouse genes to human orthologs, so this is not the original dual-species feature space. Each RDS is a list: `[[1]]` is a genes × cells `dgCMatrix`, `[[2]]` a character label vector. Original cell/gene IDs are preserved. All five label vectors are unnamed and therefore align by the native matrix column order **within that same RDS**, a provenance limitation rather than independently barcode-verified truth. Named labels in the extractor must match exact cell IDs. Only exact `singlet` and `doublet` labels enter evaluation; any other label is unknown, not automatically singlet. All supplied count cells enter all detectors; truth is removed from model-input JSON.

The shared cohort is already filtered. PBMC-A's 3,298 cells exactly match 3,178 singlets + 120 doublets; GEO's additional 341 `ambs` cells are absent, not newly filtered by this runner. Parent barcode audits found A: 3,298 matches, no conflicts; B: 3,771 matches/no conflicts and 19 benchmark-only cells; C: 5,213 matches/no conflicts and 57 benchmark-only cells. B/C RDS counts (3,660/130 and 4,954/316 singlet/doublet) differ from the GEO table (3,666/128 and 4,975/308, plus 452/862 ambs). The shared labels were retained; unmatched GEO labels were not fabricated or used to relabel cells. Operational negatives are assay-relative, not proven biological singlets. Demuxlet misses same-donor doublets, hashing misses same-tag doublets, and species labels miss same-species doublets.

### Labeled population and coverage (seed 42; identical across methods)

'''+table(cohorts,list(cohorts.columns))+'''

`n_positive` counts reference doublets; prevalence uses all labeled input cells. For every suite record, score and call coverage are 1.0, so finite-score pairwise common cells equal the entire labeled cohort, with zero exclusively scored cells for either method. This equality is specific to these completed runs, not an assumption for future failures.

## Actual configuration and environment

This is a **native-default end-to-end comparison**, not an equal-parameter mechanistic experiment. All score directions are high = doublet. No truth prevalence informed priors, thresholds, features, or seed selection, and no algorithm was changed after viewing scores.

- **scTidy:** frozen `sctidy-style-1.0`; `run_scdblfinder(source='X', library_column='capture', expected_doublet_rate=None, clusters_column=None, seed=seed, n_jobs=1)`. Native defaults: `n_features=1352`, `n_components=20`, `n_artificial=None` (internally max(100,2n)), `n_iterations=3`, `min_cells=30`, `overwrite=False`, `inplace=False`. One metadata capture ID per resolved library. Expected rate is the native 10x heuristic `0.008*n/1000`; it is not chemistry-specific truth. The internally derived capture RNG seed is not necessarily the input integer seed (see frozen source).
- **R scDblFinder 1.20.2:** counts-only `SingleCellExperiment`, `set.seed(seed)`, `scDblFinder(sce, clusters=NULL, BPPARAM=SerialParam())`; `knownDoublets=NULL`, `dbr=NULL`, native `dbr.per1k=.008`, `nfeatures=1352`, `dims=20`, `iter=3`, native processing/training/threshold defaults. No truth/knownDoublets supplied. Complete inspected function defaults are preserved in [r-environment.json](provenance/r-environment.json).
- **Scrublet 0.2.3:** direct `Scrublet(sparse_counts, random_state=seed)` and `scrub_doublets(verbose=False)`. Constructor defaults: expected rate **.1** (not Scanpy wrapper .06), stdev=.02, sim_doublet_ratio=2, n_neighbors=None. Native scoring defaults include min_counts=3, min_cells=3, variability percentile=85, 30 PCs, arpack, log_transform=False, mean_center=True, normalize_variance=True, approximate neighbors=True; all inspected signatures are in [environment.json](provenance/environment.json).

Thus methods differ in priors and processing; thresholds and prior mechanisms are not controlled to be equivalent. The automatic-rate heuristics can overcall relative to a species-label prevalence, which is not total biological doublet prevalence.

Observed environment: Python 3.12.11; numpy 2.2.6, scipy 1.15.2, pandas 2.3.1, anndata 0.12.0, scikit-learn 1.7.1, isolated xgboost-cpu 3.4.1, scanpy 1.11.3, Scrublet 0.2.3; R 4.4.3, scDblFinder 1.20.2, SingleCellExperiment 1.28.1, Matrix 1.7.4, BiocParallel 1.40.2, R xgboost 3.1.2.1. Linux x86_64/glibc 2.35 was recorded in run metadata. Version/default receipts were collected read-only after the suite from existing environments; **they are not a pre-run dependency lock or guarantee of bit-identical reproduction**. R xgboost emitted deprecation warnings retained in private stderr. Workers load the frozen detector explicitly; helper imports used hash-identical checkout files, not wholly vendored dependencies. Source hashes establish code identity, not complete environment isolation.

## Primary seed-42 results: ranking and native operational calls

AP is `sklearn.metrics.average_precision_score` (**not trapezoidal PR area**). AUROC and AP measure ranking, not probability calibration. Native precision/recall/F1 and call fraction are reported separately; no threshold was fitted to truth. Undefined metrics are NA rather than invented zeros.

'''+table(main,list(main.columns))+'''

[Full primary table with population, coverage, resources and hashes](results/primary.csv).

![Per-library AP](figures/ap_by_library.svg)

![Five-library PR curves](figures/pr_five_libraries.svg)

### Paired AP differences on identical labeled finite-score cells

Positive differences favor scTidy. Common-cell AP is recomputed from saved predictions, not inferred by subtracting incomparable populations.

'''+table(pres,list(pres.columns))+'''

[All seed/common-cell differences and exclusive counts](results/paired_ap.csv).

**Species-mixture threshold risk:** hm-6k reference prevalence is 171/6,806 (2.5125%). At seed 42, scTidy calls 501 cells (7.3612%), precision .341317, recall 1.0, F1 .508929; R calls 519 (7.6256%), precision .329480, recall 1.0, F1 .495652; Scrublet calls 162 (2.3803%), precision .932099, recall .883041, F1 .906907. Removing every scTidy/R native positive could discard many assay-reference negatives. They are not necessarily biological false positives (same-species doublets are unobserved), but this is a concrete over-removal risk relative to the reference. Strong AUROC does not negate scTidy's AP gap or establish calibrated probabilities. Conversely, pbmc-ch Scrublet's high precision (1.0) comes with only 5 called cells and recall .001965; high precision alone is not adequate detection.

## Repeat-seed stability (not best-seed selection)

Primary seed 42 plus 17/2026 were evaluated on the four smallest captures; no seed stability is claimed for pbmc-ch. Full threshold/ranking/resource values are in [repeat_seeds.csv](results/repeat_seeds.csv) (36 rows, including primary seed for these four libraries).

'''+table(ranges,list(ranges.columns))+'''

![AP across fixed seeds](figures/repeat_seed_ap.svg)

The hm-6k disadvantage remains at all three seeds; changing seeds is not a remedy or license to report the best seed. Three seeds are a limited descriptive stability check, not uncertainty intervals or a significance test.

## Resource costs and failures

All 39 suite runs finished within 1,800 seconds and 16 GiB observed RSS. Runs were serial, with OMP/OpenBLAS/MKL/NUMBA/VECLIB thread environment values set to 1 and explicit method thread controls where exposed. Wall time includes worker interpreter/package startup, data loading, scoring and writing predictions, but not the parent's RDS extraction/matrix transposition. psutil sampled process plus descendants approximately every .2 seconds; summing RSS can double-count shared pages and miss short peaks. These are observed process estimates, not precise unique resident memory or OS-enforced maxima. Cache/warm-start, package startup, run order and hardware affect timings; no randomized timing trial was performed. Full CPU model/core/RAM metadata was not captured at run time, limiting cross-machine resource interpretation.

'''+table(resources,list(resources.columns))+'''

![End-to-end resource costs](figures/resources.svg)

All 45 attempts, including the setup failure, have [status records](results/all_attempts.csv). The original workers do **not** independently checkpoint scores before native threshold selection; therefore amendment 002's requested score-success/threshold-success separation was not implemented as a general recovery mechanism. No threshold failure occurred in this suite, all score/call coverage is complete, and existing metrics are unaffected. The generator's observed score/threshold flags describe saved outputs only. The full-coverage pilot was likewise unaffected. Do not claim that future automatic-threshold failures would preserve scores with these workers.

## Protocol history and limits of the conclusion

[Archived protocol copy](PROTOCOL.original.md), [current protocol](PROTOCOL.md), [amendment 001](PROTOCOL.amendment-001.json), and [amendment 002](PROTOCOL.amendment-002.md) retain the history rather than resetting the freeze. **Archival discrepancy:** the initial v1 hash `00011e54c4780ae984f41ee4d963da23458d27fe7961f5f7dd3031dbe9a2ec63` is preserved in the original receipt/hash record, but the file now named `PROTOCOL.original.md` is the amendment-001 version, recorded as `13a1019345359bf19e9df8977d1ff459b4f5331f9049646af1622789167830ad`. It must not be represented as recovered initial-v1 bytes. On 2026-12-09 the project name was changed from ScTidy to scTidy in the three Markdown protocol files (no other change); the old and new hashes are in the [rename receipt](provenance/rename-2026-12-09-receipt.json). Current per-file hashes and this limitation are in [protocol-hashes.json](provenance/protocol-hashes.json), with the [original amendment-001 receipt](provenance/amendment-001-original-receipt.json). The independent amendment-002 receipt records no runs.jsonl at recording time but explicitly does not certify that no worker had started; no blanket claim is made that every clarification preceded all real scoring. The direct Scrublet .1 correction was documented as pre-score; method-source hashes stayed unchanged. Amendment 002's common-cell metrics, related-study grouping, reference-label distinctions and native-default framing are applied here, while the score/threshold-worker limitation above remains explicit.

The results support a bounded statement: **this version showed higher AP on four PBMC captures, but a repeatable AP limitation on the species mixture and method-specific threshold trade-offs.** They do not demonstrate universal qualification, R equivalence, unseen external validation, homotypic accuracy, chemistry generalization, calibrated probabilities, or correctness of the rest of scTidy. These historical data were used by the original R method's authors, including development work; comparisons are transparent reproductions on shared benchmark representations, not a fresh unseen holdout. Three heterogeneous study groups, imperfect/pre-filtered reference labels, and 11 unresolved members limit scope. No formal cell-level significance test or universal pass margin is asserted. scTidy remains experimental.

## Attribution, acquisition, and reproduction

Data: Nan Miles Xi and Jingyi Jessica Li, *Benchmarking computational doublet-detection methods for single-cell RNA sequencing data*, [Zenodo DOI 10.5281/zenodo.4562782](https://doi.org/10.5281/zenodo.4562782), **[CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)**. Derived changes here are sparse MTX export, preserved source axes, exact label whitelist, and score/metric/figure computation; not new raw data or reannotation. The software licenses are separate from the dataset license. Cite the source studies as well:

- Xi NM, Li JJ. Cell Systems 12, 176–194.e6 (2021). [10.1016/j.cels.2020.11.008](https://doi.org/10.1016/j.cels.2020.11.008).
- Kang HM et al. Nature Biotechnology 36, 89–94 (2018). [10.1038/nbt.4042](https://doi.org/10.1038/nbt.4042).
- Stoeckius M et al. Genome Biology 19, 224 (2018). [10.1186/s13059-018-1603-1](https://doi.org/10.1186/s13059-018-1603-1).
- Zheng GXY et al. Nature Communications 8, 14049 (2017). [10.1038/ncomms14049](https://doi.org/10.1038/ncomms14049).
- Germain PL et al. *Doublet identification in single-cell sequencing data using scDblFinder*. F1000Research 10, 979. [10.12688/f1000research.73600.2](https://doi.org/10.12688/f1000research.73600.2).
- Wolock SL, Lopez R, Klein AM. *Scrublet: Computational Identification of Cell Doublets in Single-Cell Transcriptomic Data*. Cell Systems 8, 281–291.e9 (2019). [10.1016/j.cels.2018.11.005](https://doi.org/10.1016/j.cels.2018.11.005).

Download the fixed archive (749,858,998 bytes; published MD5 `72d393ecc0fecf5bb91571ccd985f233`), retain attribution, and verify checksums:

```sh
curl -L 'https://zenodo.org/api/records/4562782/files/real_datasets.zip/content' -o real_datasets.zip
printf '72d393ecc0fecf5bb91571ccd985f233  real_datasets.zip\\n' | md5sum -c -
unzip real_datasets.zip -d raw-rds
# Set local paths, using the existing environments; do not upgrade them.
export BENCH_PROJECT=/path/to/scTidy
export BENCH_DATA=/path/to/private/extracted
export BENCH_RESULTS=/path/to/private/results
export BENCH_SNAPSHOT=/path/to/frozen/benchmark-snapshot
export BENCH_PYTHON=/path/to/existing/python
export BENCH_RSCRIPT=/path/to/existing/Rscript
export BENCH_PYTHONPATH=/path/to/isolated/dependencies
# Locate each archive member under raw-rds, then export all five resolved captures:
for d in pbmc-1A-dm pbmc-1B-dm pbmc-1C-dm pbmc-ch hm-6k; do
  "$BENCH_RSCRIPT" "$BENCH_PROJECT/benchmarks/scdblfinder/extract_rds.R" \\
    "raw-rds/$d.rds" "$BENCH_DATA/$d" "$d"
done
# Requires a source snapshot matching provenance/source-hashes.json.
bash "$BENCH_PROJECT/benchmarks/scdblfinder/run_suite.sh" > suite.log 2>&1
# Generation only: reads saved predictions; never invokes model workers.
"$BENCH_PYTHON" "$BENCH_PROJECT/benchmarks/scdblfinder/summarize.py" \\
  --results "$BENCH_RESULTS" --suite-log suite.log \\
  --audit independent-audit.json --snapshot "$BENCH_SNAPSHOT" \\
  --data "$BENCH_DATA" --output "$BENCH_PROJECT/benchmarks/scdblfinder"
```

`--audit` expects the independent audit JSON produced for those saved attempts, not a supplied claim that new run IDs match the old audit. For regenerating these exact artifacts use the archived original suite log/audit and private results; fresh runs require a fresh independent audit. Environment receipts are evidence of observed versions, not a portable conda/pip lock. Publishing only this compact report, tables, figures, provenance IDs/checksums and code does not publish raw data or per-cell predictions; those can be regenerated from the attributed public source. See [README](README.md) for the harness entry points.
'''
 # The training-validity correction must survive historical artifact regeneration.
 warning = (Path(__file__).resolve().parent/'baseline_repair/WARNING.md').read_text()
 (out/'VALIDATION_REPORT.md').write_text(warning + text)

def main():
 ap=argparse.ArgumentParser(description=__doc__)
 for k in ['results','suite-log','audit','snapshot','data','output']:ap.add_argument('--'+k,required=True)
 generate(ap.parse_args())
if __name__=='__main__':main()
