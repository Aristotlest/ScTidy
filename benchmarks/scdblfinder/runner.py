#!/usr/bin/env python3
"""Run isolated benchmark workers from a verified frozen source snapshot."""
import argparse,csv,hashlib,json,os,platform,subprocess,sys,time,uuid
from pathlib import Path
import numpy as np,pandas as pd,psutil
from scipy.io import mmread,mmwrite
from scipy import sparse
from metrics import evaluate

def digest(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def verify_snapshot(snapshot,project):
 m=json.loads((snapshot/'snapshot.json').read_text())
 if not m.get('before_real_model_scores'): raise RuntimeError('snapshot lacks pre-score attestation')
 for n,h in m['sources_sha256'].items():
  if digest(snapshot/n)!=h or digest(project/n)!=h: raise RuntimeError(f'frozen source hash mismatch: {n}')
 return m
def kill_tree(p):
 try: root=psutil.Process(p.pid); children=root.children(recursive=True)
 except psutil.Error: children=[]
 for q in reversed(children):
  try:q.kill()
  except psutil.Error:pass
 try:p.kill()
 except ProcessLookupError:pass
 try:p.wait(timeout=10)
 except subprocess.TimeoutExpired:pass
 psutil.wait_procs(children,timeout=5)
def invoke(cmd,work,timeout,limit,env):
 start=time.monotonic(); peak=0; reason=None
 with open(work/'stdout.log','wb') as so,open(work/'stderr.log','wb') as se:
  p=subprocess.Popen(cmd,stdout=so,stderr=se,cwd=work,env=env,start_new_session=True)
  proc=psutil.Process(p.pid)
  while p.poll() is None:
   try:
    ps=[proc]+proc.children(recursive=True); rss=sum(x.memory_info().rss for x in ps if x.is_running()); peak=max(peak,rss)
    if rss>limit: reason='rss_limit'; kill_tree(p); break
   except psutil.Error:pass
   if time.monotonic()-start>=timeout: reason='timeout'; kill_tree(p); break
   time.sleep(.2)
  rc=p.wait()
 return rc,time.monotonic()-start,peak,reason

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--dataset',required=True);ap.add_argument('--seed',type=int,default=42);ap.add_argument('--methods',nargs='+',default=['sctidy','scrublet','scdblfinder']);ap.add_argument('--data',required=True);ap.add_argument('--results',required=True);ap.add_argument('--snapshot',required=True);ap.add_argument('--project',default='.',help='project checkout path');ap.add_argument('--python',required=True);ap.add_argument('--rscript',required=True);ap.add_argument('--pythonpath',default='',help='optional isolated dependency path');ap.add_argument('--timeout',type=int,default=1800);ap.add_argument('--rss-gib',type=float,default=16);a=ap.parse_args()
 project=Path(a.project).resolve();snap=Path(a.snapshot).resolve(); data=Path(a.data).resolve()/a.dataset; results=Path(a.results).resolve(); results.mkdir(parents=True,exist_ok=True)
 manifest=json.loads((project/'benchmarks/scdblfinder/manifest.json').read_text()); entry=next((x for x in manifest['datasets'] if x['id']==a.dataset),None)
 if not entry or entry.get('status')!='resolved':raise RuntimeError('dataset is not manifest-resolved')
 sh=verify_snapshot(snap,project); inp=data/'counts.genes_by_cells.mtx'; meta=json.loads((data/'extract-metadata.json').read_text()); cells=Path(data/'cell_ids.tsv').read_text().splitlines(); genes=Path(data/'gene_ids.tsv').read_text().splitlines(); truth=pd.read_csv(data/'labels.tsv',sep='\t')['truth'].fillna('unknown').tolist()
 mat=mmread(inp).tocsr()
 if mat.shape!=(len(genes),len(cells)) or len(set(cells))!=len(cells) or len(set(genes))!=len(genes) or len(truth)!=len(cells):raise ValueError('count/axis/truth inconsistency')
 # Model payload has no labels/truth; matrix is converted once to cell x feature orientation.
 runid=f"{a.dataset}-seed{a.seed}-{uuid.uuid4().hex}"; work=results/runid;work.mkdir()
 counts=work/'counts.cells_by_genes.mtx';mmwrite(counts,mat.T.tocsr())
 payload={'matrix':str(counts),'cell_ids':cells,'feature_ids':genes,'capture_id':entry['capture_id'],'seed':a.seed}
 modelin=work/'model-input.json';modelin.write_text(json.dumps(payload));
 if 'truth' in json.loads(modelin.read_text()) or 'labels' in json.loads(modelin.read_text()):raise AssertionError('truth leakage')
 (work/'truth.private.json').write_text(json.dumps(dict(cell_ids=cells,truth=truth)))
 for method in a.methods:
  attempt=work/method;attempt.mkdir();pred=attempt/'predictions.csv'
  if method=='sctidy':cmd=[a.python,str(snap/'scdblfinder_worker.py'),str(snap),str(project),str(modelin),str(pred)]
  elif method=='scrublet':cmd=[a.python,str(snap/'scrublet_worker.py'),str(modelin),str(pred)]
  elif method=='scdblfinder':cmd=[a.rscript,str(snap/'scdblfinder.R'),str(modelin),str(pred)]
  else:raise ValueError(method)
  env=os.environ.copy();env.update({k:'1' for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','VECLIB_MAXIMUM_THREADS']});env['PYTHONPATH']=str(project)+os.pathsep+str(snap)+os.pathsep+(a.pythonpath+os.pathsep if a.pythonpath else '')+env.get('PYTHONPATH','');env['BENCH_PROJECT_ROOT']=str(project)
  rc,wall,rss,stop=invoke(cmd,attempt,a.timeout,int(a.rss_gib*1024**3),env)
  status=stop or ('ok' if rc==0 else 'failed');audit_file=attempt/'audit.json';rec={'run_id':runid,'dataset':a.dataset,'method':method,'seed':a.seed,'status':status,'returncode':rc,'wall_seconds':wall,'peak_rss_bytes':rss,'command':cmd,'source_snapshot':str(snap),'source_snapshot_manifest_sha256':digest(snap/'snapshot.json'),'input_sha256':digest(inp),'count_cells':len(cells),'platform':platform.platform(),'python':platform.python_version(),'host':platform.node(),'stderr_file':str(attempt/'stderr.log'),'stdout_file':str(attempt/'stdout.log'),'prediction_file':str(pred) if pred.exists() else None,'audit_file':str(audit_file) if method=='sctidy' and audit_file.exists() else None,'truth_file_private':str(work/'truth.private.json')}
  if status=='ok':
   if not pred.exists():rec['status']='missing_predictions'
   elif method=='sctidy' and not audit_file.exists():rec['status']='missing_audit'
   else:
    p=pd.read_csv(pred,dtype={'cell_id':str});
    if p.cell_id.duplicated().any() or set(p.cell_id)!=set(cells):rec['status']='invalid_prediction_ids';rec['prediction_error']={'missing':list(set(cells)-set(p.cell_id))[:10],'extra':list(set(p.cell_id)-set(cells))[:10]}
    else:
     p=p.set_index('cell_id').loc[cells];rec['prediction_sha256']=digest(pred)
     if method=='sctidy':
      try:
       audit=json.loads(audit_file.read_text())
       if audit.get('implementation_sha256') != digest(snap/'_scdblfinder.py'):
        rec['status']='audit_implementation_mismatch'
       else:
        rec['audit_sha256']=digest(audit_file);rec['audit_summary']={'algorithm_version':audit.get('algorithm_version'),'libraries':len(audit.get('libraries',{}))}
      except Exception as exc:
       rec['status']='invalid_audit';rec['audit_error']=str(exc)
     if rec['status']=='ok':rec['metrics']=evaluate(cells,truth,p.score.to_numpy(),p['class'].to_numpy())
  recpath=results/'runs.jsonl'
  with open(recpath,'a') as f:f.write(json.dumps(rec,allow_nan=False)+'\n')
  print(json.dumps(rec))
if __name__=='__main__':main()
