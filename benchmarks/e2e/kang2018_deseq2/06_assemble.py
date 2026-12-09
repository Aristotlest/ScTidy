# SPDX-License-Identifier: GPL-3.0-or-later
"""Assemble results.json and markdown table fragments from out*/ metric tables (no recomputation).
usage: python -I -B 06_assemble.py REPRO_DIR"""
import glob, hashlib, json, sys
if sys.argv[1:2] in (['-h'], ['--help']) or len(sys.argv) - 1 != 1:  # usage guard (repository copy)
    print(__doc__)
    sys.exit(0 if sys.argv[1:2] in (['-h'], ['--help']) else 2)
import pandas as pd
rd = sys.argv[1]


def _md(df, index=True):
    df = df.reset_index() if index else df
    cols = [str(c) for c in df.columns]
    rows = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    rows += ['| ' + ' | '.join(str(v) for v in r) + ' |' for r in df.itertuples(index=False)]
    return '\n'.join(rows)
pd.DataFrame.to_markdown = _md
def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
res, md = {}, []
for inp, od in [('singlet', 'out'), ('alldroplets', 'out_alldroplets')]:
    core = json.load(open(f'{rd}/{od}/metrics_core.json'))
    rec = pd.read_csv(f'{rd}/{od}/recovery_vs_published.tsv', sep='\t')
    lfc = pd.read_csv(f'{rd}/{od}/log2fc_vs_published.tsv', sep='\t')
    lfl = pd.read_csv(f'{rd}/{od}/sctidy_vs_r_like_for_like.tsv', sep='\t')
    agr = pd.read_csv(f'{rd}/{od}/agreement_with_published.tsv', sep='\t')
    res[inp] = {'C1': core['C1'], 'C2': core['C2'], 'best_config': core['best_config'],
                'recovery': rec.to_dict(orient='records'), 'log2fc_vs_published': lfc.to_dict(orient='records'),
                'like_for_like': lfl.to_dict(orient='records'),
                'agreement_ALL': agr[agr.cell_type == 'ALL'].to_dict(orient='records'),
                'qvalue_info': core['qvalue_info'], 'selection_op_check': core['selection_op_check']}
    md.append(f'\n#### [{inp}] agreement with published rows (pooled, n=5879)\n')
    a = agr[(agr.cell_type == 'ALL') & agr.route.str.startswith('F_') & agr.variable.isin(['baseMean', 'log2FoldChange', 'stat', 'neglog10_pvalue'])]
    md.append(a.pivot(index='route', columns='variable', values='pearson').round(5).to_markdown())
    md.append('\n\nmedian relative difference:\n')
    md.append(a.pivot(index='route', columns='variable', values='median_rel').round(4).to_markdown())
    md.append(f'\n\n#### [{inp}] recovery of published sets (union)\n')
    md.append(rec[rec.cell_type == 'UNION'].drop(columns='cell_type').round(4).to_markdown(index=False))
    md.append(f'\n\n#### [{inp}] per cell type: recall / precision / Jaccard / n (published n)\n')
    t = rec[rec.route.isin(['F_stim_bpT', 'L_stim', 'S_stim', 'E_stim', 'SE_stim']) & (rec.cell_type != 'UNION')].copy()
    t['v'] = t.apply(lambda r: f"{r.recall:.3f}/{r.precision:.3f}/{r.jaccard:.3f}/{int(r.n_route)} ({int(r.n_published)})", axis=1)
    md.append(t.pivot(index='cell_type', columns='route', values='v').to_markdown())
    md.append(f'\n\n#### [{inp}] log2FC vs published rows (pooled)\n')
    md.append(lfc[lfc.cell_type == 'ALL'].drop(columns='cell_type').round(4).to_markdown(index=False))
    md.append(f'\n\n#### [{inp}] scTidy vs R like-for-like\n')
    md.append(lfl.drop(columns=['n_tested_sctidy', 'n_tested_r']).round(4).to_markdown(index=False))
    md.append('\n')
outs = sorted(glob.glob(f'{rd}/out*/**/*.tsv*', recursive=True) + glob.glob(f'{rd}/data*/**/*', recursive=True))
res['sha256_outputs'] = {p.replace(rd + '/', ''): sha(p) for p in outs if not p.endswith('/') and '.' in p.split('/')[-1]}
json.dump(res, open(f'{rd}/results_tables.json', 'w'), indent=1, default=str)
open(f'{rd}/diagnostics/tables_fragment.md', 'w').write('\n'.join(md))
print('\n'.join(md))
