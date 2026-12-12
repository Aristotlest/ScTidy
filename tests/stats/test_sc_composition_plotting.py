import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from sctidy.stats.composition_plotting import (
    prepare_cell_type_percentage as prepare,
    plot_cell_type_percentage as plot,
)

def meta():
 return pd.DataFrame({'group':['s1']*5+['s2']*4,'celltype':['A','A','B','C','C','A','B','B','C']},index=[f'c{i}' for i in range(9)])

def test_counts_orders_zero_categories_and_source_immutable():
 m=meta();before=m.copy(deep=True);p=prepare(m,groupby='group',group_order=['s2','s1'],cell_type_order=['C','B','A'])
 t=p['table'];assert p['group_levels']==['s2','s1'] and p['cell_type_levels']==['C','B','A']
 assert t.loc[(t.group=='s1')&(t.cell_category=='B'),'n'].iloc[0]==1
 assert t.loc[(t.group=='s2')&(t.cell_category=='C'),'n'].iloc[0]==1
 np.testing.assert_allclose(t.groupby('group',observed=False).percentage.sum(),[100,100])
 pd.testing.assert_frame_equal(m,before)

def test_render_labels_lines_and_invalid_inputs():
 p=plot(prepare(meta(),groupby='group',cell_type_order=['A','B','C']),color_values={'A':'red','B':'blue','C':'green'},show_value=True,show_line=True)
 p.draw()
 with tempfile.TemporaryDirectory() as d:
  f=Path(d)/'composition.png';p.save(f,width=6,height=4,dpi=80,verbose=False);assert f.stat().st_size>1000
 with pytest.raises(ValueError):prepare(meta(),groupby='group',group_order=['s1','s1'])
 with pytest.raises(ValueError):plot(prepare(meta(),groupby='group'),color_values={'A':'bad','B':'blue','C':'green'})
