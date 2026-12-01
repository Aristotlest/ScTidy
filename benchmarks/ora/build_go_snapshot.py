"""Explicit snapshot build, after export_reference_data.R; uses existing environments only."""
import argparse
from pathlib import Path
from gene_annotation_db import _build_go_annotation_db

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('reference_dir',type=Path)
    parser.add_argument('--r-library',type=Path,required=True,help='R library of the Bioconductor 3.20 installation (org.*.eg.db, GO.db)')
    parser.add_argument('--output',type=Path,default=Path('annotations/go_3.20.sqlite'))
    args = parser.parse_args()
    lib = args.r_library
    _build_go_annotation_db({'hsa':lib/'org.Hs.eg.db/extdata/org.Hs.eg.sqlite',
                             'mmu':lib/'org.Mm.eg.db/extdata/org.Mm.eg.sqlite'},
                            lib/'GO.db/extdata/GO.sqlite',args.output,reference_dir=args.reference_dir)
    print(f'GO snapshot: {args.output.stat().st_size} bytes',flush=True)
