"""Run synthetic expression against explicit user-supplied official TSV tables.

Source checkout: python -B /path/to/scTidy/examples/cellchat_db_selection.py --source-checkout --db-dir /path/to/export
Installed module: python -B /path/to/example.py --db-dir /path/to/export
The latter deliberately does not bootstrap the checkout or install anything.
"""
import argparse
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-checkout', action='store_true')
    parser.add_argument('--db-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.source_checkout:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import numpy as np
    import pandas as pd
    import anndata as ad
    from sctidy.communication.cellchat import (
        import_cellchat_db,
        select_cellchat_resource,
        infer_cellchat_native,
    )
    metadata = dict(species='human', package_version='2.2.0',
        source_commit='623f48f7bb0ddf3b317055d1581150fcc5fad4e3',
        schema='CellChatDB-2.2.0-native', database_version='CellChatDB v1+v2',
        provenance='Explicit caller-supplied official human native TSV export')
    database = import_cellchat_db(species='human', metadata=metadata, directory=args.db_dir)
    row = database['tables']['interaction'].loc['TGFB1_TGFBR1_TGFBR2']
    genes = ['TGFB1','TGFBR1','TGFBR2']
    for name in ['agonist','antagonist','co_I_receptor']:
        genes.extend(v for v in database['tables']['cofactor'].loc[row[name]] if v)
    genes = list(dict.fromkeys(genes))
    x = np.ones((24,len(genes))); x[:12,:3]=5; x[12:,3:]=4
    a = ad.AnnData(np.log1p(x),obs=pd.DataFrame({'group':['a']*12+['b']*12},
        index=[f'c{i}' for i in range(24)]),var=pd.DataFrame(index=genes))
    a.uns['sctidy']={'sources':{'X':{'kind':'log1p_normalized'}}}
    selection = select_cellchat_resource(a,database=database,source='X',groupby='group',
                                         species='human',p_value_cutoff=1)
    result = infer_cellchat_native(a,selection=selection,source='X',groupby='group',
                                   species='human',n_boot=2)
    print('Synthetic only; not full CellChat:',selection['counts'])
    print(result['interactions'][['interaction_id','source','target','prob']].to_string(index=False))


if __name__ == '__main__':
    main()
