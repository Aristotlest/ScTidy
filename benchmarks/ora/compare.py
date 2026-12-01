"""Compare R fixtures and the same-period live Python run, reporting maximum errors."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def compare(reference, python):
    report = {'python_timing':json.loads((python/'timing.json').read_text()),
              'r_versions_and_timing':(reference/'versions.txt').read_text().splitlines(), 'results':{}}
    for org in ('hsa','mmu'):
        r = pd.read_csv(reference/f'{org}_kegg_membership.tsv.gz',sep='\t',dtype=str)
        p = pd.read_csv(python/f'{org}_kegg_membership.tsv.gz',sep='\t',dtype=str)
        r_pairs = set(map(tuple,r.iloc[:,:2].to_numpy()))
        p_pairs = set(map(tuple,p.iloc[:,:2].to_numpy()))
        report[org+'_live_membership_symmetric_difference'] = len(r_pairs ^ p_pairs)
    for rfile in sorted(reference.glob('*_all.tsv.gz')):
        stem = rfile.name.removesuffix('_all.tsv.gz')
        for mode in (('all','significant','simplified') if '_go' in stem else ('all','significant')):
            name = stem+'_'+mode
            r = pd.read_csv(reference/(name+'.tsv.gz'),sep='\t').set_index(['cluster','ID']).sort_index()
            p = pd.read_csv(python/(name+'.tsv.gz'),sep='\t').set_index(['cluster','ID']).sort_index()
            common = r.index.intersection(p.index)
            result = {'r_rows':len(r),'python_rows':len(p),
                      'intersection':len(common),'only_R':len(r.index.difference(p.index)),
                      'only_Python':len(p.index.difference(r.index)),
                      'term_symmetric_difference':len(r.index.symmetric_difference(p.index))}
            for col in ('pvalue','p.adjust','qvalue','RichFactor','FoldEnrichment','zScore'):
                a,b = r.loc[common,col].to_numpy(float),p.loc[common,col].to_numpy(float)
                finite = np.isfinite(a)&np.isfinite(b)
                result[col+'_max_relative_error'] = float(np.max(np.abs(a[finite]-b[finite])/np.maximum(np.abs(a[finite]),np.finfo(float).tiny))) if finite.any() else None
                result[col+'_max_absolute_error'] = float(np.max(np.abs(a[finite]-b[finite]))) if finite.any() else None
                result[col+'_NA_mismatch'] = int(np.sum(np.isnan(a)!=np.isnan(b)))
            for col in ('Count','GeneRatio','BgRatio','Description'):
                result[col+'_mismatches'] = int((r.loc[common,col]!=p.loc[common,col]).sum())
            result['geneID_membership_mismatches'] = sum(set(str(a).split('/'))!=set(str(b).split('/'))
                for a,b in zip(r.loc[common,'geneID'],p.loc[common,'geneID']))
            report['results'][name] = result
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('python',type=Path)
    parser.add_argument('--reference',type=Path,default=Path('benchmarks/ora/fixture'))
    parser.add_argument('--output',type=Path,default=Path('benchmarks/ora/comparison.json'))
    args=parser.parse_args()
    report=compare(args.reference,args.python)
    args.output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(report,indent=2,ensure_ascii=False))
