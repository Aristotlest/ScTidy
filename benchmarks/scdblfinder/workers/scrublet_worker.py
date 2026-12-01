import json,sys
import numpy as np,pandas as pd
from scipy.io import mmread
import scrublet as scr
z=json.load(open(sys.argv[1])); x=mmread(z['matrix']).tocsr()
s=scr.Scrublet(x, random_state=int(z['seed']))
# Native default expected_doublet_rate=.1 in Scrublet 0.2.3; do not override.
scores,calls=s.scrub_doublets(verbose=False)
pd.DataFrame({'cell_id':z['cell_ids'],'score':scores,'class':np.where(calls,'doublet','singlet')}).to_csv(sys.argv[2],index=False)
