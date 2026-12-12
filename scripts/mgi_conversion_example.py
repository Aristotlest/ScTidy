"""Run offline examples against delivered SQLite databases; synthetic counts only."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    import pandas as pd
    from sctidy.core.gene_annotation_db import convert_gene_ids
    from sctidy.io.object_io import create_sc_object
    from sctidy.pp.features import annotate_sc_features

    for species, ids, target, expected in (
        ('human', ['7157', 'ENSG00000141510', 'TP53'], 'mouse', 'Trp53'),
        ('mouse', ['22059', 'ENSMUSG00000059552', 'Trp53'], 'human', 'TP53'),
    ):
        result = convert_gene_ids(ids, species=species, target_species=target)
        assert result.gene_symbol.tolist() == [expected] * 3
        print(result[['gene_symbol', 'source_gene_symbol', 'mapping_status']].to_string())
    counts = pd.DataFrame([[3, 2, 1], [0, 1, 0]], index=['cell-1', 'cell-2'],
                          columns=['ENSG00000141510', 'ENSG00000198727', 'ENSG_NOT_IN_DATABASE'])
    obj = create_sc_object(counts)
    annotated = annotate_sc_features(obj, species='human')
    assert annotated.features.gene_symbol.iloc[0] == 'TP53'
    assert annotated.adata.var_names.equals(obj.adata.var_names)
    print(annotated.features[['gene_symbol', 'gene_label', 'qc_mt', 'qc_ribo', 'qc_hb']].to_string())


if __name__ == '__main__':
    main()
