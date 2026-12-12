"""Synthetic fixed ICA-space PQ reconstruction; no expression/real data used."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
import argparse
import pandas as pd
from plotnine import ggplot, aes, geom_segment, geom_point, theme_bw, labs
from sctidy.trajectory.monocle2_ica_ordering import order_monocle2_ica_cells


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', help='Explicit opt-in to save plot and tables')
    args = parser.parse_args()
    out = Path(args.output_dir) if args.output_dir else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    embedding = pd.DataFrame([[-4,0],[-2,0],[0,0],[2,0],[5,0],[0,1.5],[0,3.5],[0,6]],
        index=[f'c{i}' for i in range(8)], columns=['IC1','IC2'])
    result = order_monocle2_ica_cells(embedding, n_paths=2)
    points = embedding.join(result['ordering'])
    points['State'] = points.State.astype(str)
    segments = result['cell_ordering_edges'].copy()
    for column, endpoint, coordinate in [('x','source','IC1'),('y','source','IC2'),('xend','target','IC1'),('yend','target','IC2')]:
        segments[column] = segments[endpoint].map(embedding[coordinate])
    plot = (ggplot(points, aes('IC1','IC2',color='State')) +
        geom_segment(data=segments,mapping=aes(x='x',y='y',xend='xend',yend='yend'),inherit_aes=False,color='grey') +
        geom_point(size=3) + theme_bw() + labs(title='Synthetic ICA PQ reconstruction (R multi-path validation pending)'))
    figure = plot.draw()
    if out is not None:
        figure.savefig(out/'ica-pq.png', dpi=120)
        result['ordering'].to_csv(out/'ordering.csv')
        result['cell_ordering_edges'].to_csv(out/'cell-ordering-edges.csv',index=False)
    from matplotlib import pyplot as plt
    plt.close(figure)
    print('plotnine.draw executed; saved artifacts:' if out else
          'plotnine.draw executed; no files saved', out or '')


if __name__ == '__main__':
    main()
