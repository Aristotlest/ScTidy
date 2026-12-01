"""Live Python half of the synthetic oracle; explicit outputs only in chosen directory."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import json
import pandas as pd
from overrepresentation import run_overrepresentation_analysis
from _ora_data import _kegg_data


def main(output):
    output.mkdir(parents=True,exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    markers = pd.read_csv('benchmarks/ora/markers.tsv',sep='\t')
    for org in ('hsa','mmu'):
        frame = markers.loc[markers.organism == org]
        print('Live KEGG',org,datetime.now(timezone.utc).isoformat(),flush=True)
        sets,names = _kegg_data(org)
        pd.DataFrame([(t,g) for t,genes in sets.items() for g in sorted(genes)],
                     columns=['term','gene']).to_csv(output/f'{org}_kegg_membership.tsv.gz',sep='\t',index=False)
        for db in (('kegg','go') if org=='hsa' else ('kegg',)):
            for mode in (('all','significant','simplified') if db=='go' else ('all','significant')):
                result = run_overrepresentation_analysis(frame,pathway_database=db,organism=org,
                    simplify_go=mode=='simplified',p_value_cutoff=1 if mode=='all' else .05,
                    q_value_cutoff=1 if mode=='all' else .05)
                result.to_csv(output/f'{org}_{db}_{mode}.tsv.gz',sep='\t',index=False)
                print(org,db,mode,len(result),flush=True)
    (output/'timing.json').write_text(json.dumps({'started_utc':started,
        'finished_utc':datetime.now(timezone.utc).isoformat()},indent=2)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    main(parser.parse_args().output)
