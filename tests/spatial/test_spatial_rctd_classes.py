"""Doublet class semantics, synthetic installed-spacexr oracle and API contracts."""
from tests import _paths
import itertools
import subprocess
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from sctidy._vendor.rctd.modes import _check_pairs_type, restricted
from tests.spatial.test_spatial_deconvolution import fixture, run


# Pair order: AB, AC, AD, BC, BD, CD. No scientific data.
CASES = [
    ('uncertain_class_only', ('X','Y','X','Z'), (0,30,2,1,30,30), (40,50,25,60)),
    ('uncertain_second_swap', ('X','Y','Z','Z'), (0,30,30,1,2,30), (50,40,25,60)),
    ('class_uncertain', ('X','X','Y','Z'), (0,30,30,1,30,30), (40,25,50,60)),
    ('second_swap', ('X','Y','Y','Z'), (0,1,30,30,30,30), (50,40,25,60)),
    ('same_class', ('X','X','X','Z'), (0,1,30,2,30,30), (40,30,20,60)),
    ('reject', ('A','B','C','D'), (0,1,2,3,4,1), (40,30,20,60)),
    ('strict_confidence', ('X','X','Y','Z'), (0,30,30,5,30,30), (40,25,50,60)),
    ('confidence_below', ('X','X','Y','Z'), (0,30,30,4.999,30,30), (40,25,50,60)),
    ('penalty_equal', ('A','B','C','D'), (0,30,30,30,30,30), (20,40,50,60)),
    ('penalty_below', ('A','B','C','D'), (0,30,30,30,30,30), (19.999,40,50,60)),
    ('both_classes_swap', ('X','X','Y','Y'), (30,0,1,2,3,30), (50,40,30,25)),
]


def synthetic_case(classes, pair_values, single_values):
    values = iter(tuple(single_values) + tuple(pair_values))
    def fake_fit(design, *args, **kwargs):
        k = design.shape[1]
        return (np.full(k, .2) if k == 4 else np.array([.3,.7]) if k == 2
                else np.ones(k)), True, 1
    with patch('sctidy._vendor.rctd.modes.fit', side_effect=fake_fit), patch(
            'sctidy._vendor.rctd.modes.likelihood', side_effect=lambda *a: (np.array([-next(values)]),)):
        return restricted(np.ones((1,4)), np.ones(1), 1000, 21, 'doublet', classes=classes)


class TestRCTDClasses(unittest.TestCase):
    def test_installed_r_oracle(self):
        # Copy functions into a child environment; never modify the installed namespace.
        setup = '''ns <- asNamespace("spacexr")
        e <- new.env(parent=ns)
        f <- get("process_bead_doublet", ns); environment(f) <- e
        e$decompose_full <- function(...) list(weights=setNames(rep(.2,4), LETTERS[1:4]),converged=TRUE)
        e$get_singlet_score <- function(cell_type_profiles,bead,UMI_tot,type,...) singles[type]
        e$decompose_sparse <- function(cell_type_profiles,UMI_tot,bead,type1,type2,score_mode=FALSE,...) {
          if(score_mode) return(mat[type1,type2])
          list(weights=c(.3,.7),converged=TRUE)
        }
        '''
        scripts = [setup]
        for name, classes, pv, sv in CASES:
            scripts.append(f'''classes <- c({','.join(repr(c) for c in classes)})
            cl <- data.frame(class=classes,row.names=LETTERS[1:4])
            singles <- setNames(c({','.join(map(str,sv))}),LETTERS[1:4])
            mat <- matrix(0,4,4,dimnames=list(LETTERS[1:4],LETTERS[1:4]))
            vals <- c({','.join(map(str,pv))}); k <- 1
            for(i in 1:3) for(j in (i+1):4) {{mat[i,j] <- mat[j,i] <- vals[k]; k <- k+1}}
            for(t in LETTERS[1:4]) {{
              z <- get("check_pairs_type",ns)(NULL,NULL,1000,mat,min(vals),t,cl,5,TRUE,singles)
              cat("check", "{name}",t,z$all_pairs,z$all_pairs_class,z$singlet_score,sep="\\t"); cat("\\n")
            }}
            z <- f(list(matrix(1,1,4,dimnames=list('g',LETTERS[1:4])),LETTERS[1:4],4),'g',1000,1,cl,CONFIDENCE_THRESHOLD=5,DOUBLET_THRESHOLD=20)
            cat("process","{name}",as.character(z$spot_class),z$first_type,z$second_type,z$first_class,z$second_class,z$singlet_score,sep="\\t"); cat("\\n")
            ''')
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / 'oracle.R'
            script.write_text('\n'.join(scripts))
            completed = subprocess.run([_paths.RSCRIPT, '--vanilla', str(script)], capture_output=True, text=True, check=True)
        lines = completed.stdout.strip().splitlines()
        self.assertEqual(len(lines), len(CASES)*5)
        for row in lines:
            fields = row.split('\t')
            name, classes, pv, sv = next(c for c in CASES if c[0] == fields[1])
            pairs = dict(zip(itertools.combinations(range(4),2), pv))
            if fields[0] == 'check':
                z = _check_pairs_type(ord(fields[2])-65,pairs,min(pv),5,dict(enumerate(sv)),classes)
                self.assertEqual([z['all_pairs'],z['all_pairs_class']], [v == 'TRUE' for v in fields[3:5]], name)
                self.assertAlmostEqual(z['singlet_score'],float(fields[5]), places=6)
            else:
                w,d = synthetic_case(classes,pv,sv)
                self.assertEqual([d['spot_class'],chr(65+d['first_index']),chr(65+d['second_index'])], fields[2:5],name)
                self.assertEqual([d['first_class'],d['second_class']], [v == 'TRUE' for v in fields[5:7]],name)
                self.assertAlmostEqual(d['singlet_score'],float(fields[7]),places=6)
                ordered_checks = [_check_pairs_type(t,pairs,min(pv),5,dict(enumerate(sv)),classes)
                                  for t in (d['first_index'],d['second_index'])]
                self.assertEqual(d['all_pairs'],tuple(c['all_pairs'] for c in ordered_checks))
                self.assertEqual(d['all_pairs_class'],tuple(c['all_pairs_class'] for c in ordered_checks))
                self.assertEqual(np.count_nonzero(w),2)
                np.testing.assert_allclose(w[[d['first_index'],d['second_index']]], [.3,.7])

    def test_identity_equivalence(self):
        a = run(*fixture(),mode='doublet')
        b = run(*fixture(),mode='doublet',cell_type_classes={'B':'B','A':'A'})
        for key in ('weights','diagnostics','profiles'):
            pd.testing.assert_frame_equal(a[key],b[key])
        pd.testing.assert_series_equal(a['platform'],b['platform'])
        self.assertEqual(a['fit'],b['fit'])

    def test_mapping_nonmutation_na_and_no_aggregation(self):
        r,a = fixture(); a.obs.loc['s0','lib']='other'; a.X[1]=0
        r.obs['type']=r.obs['type'].astype('category')
        a.uns['nested']={'v':np.array([1,2])}
        rb,ab = r.copy(),a.copy(); mapping={'A':'same','B':'same'}
        base = run(r,a,mode='doublet')
        z = run(r,a,mode='doublet',cell_type_classes=mapping)
        for key in ('weights','profiles'):
            pd.testing.assert_frame_equal(z[key],base[key])
        self.assertEqual(z['fit']['cell_type_classes'],mapping)
        self.assertEqual(z['fit']['class_mapping'],mapping)
        self.assertTrue(z['weights'].iloc[:2].isna().all().all())
        self.assertTrue(z['diagnostics'].loc[['s0','s1'],['all_pairs','all_pairs_class','first_class','second_class']].isna().all().all())
        for obj,before in ((r,rb),(a,ab)):
            self.assertEqual((obj.X != before.X).nnz,0)
            pd.testing.assert_frame_equal(obj.obs,before.obs)
            pd.testing.assert_frame_equal(obj.var,before.var)
        np.testing.assert_array_equal(a.obsm['spatial'],ab.obsm['spatial'])
        np.testing.assert_array_equal(a.uns['nested']['v'],ab.uns['nested']['v'])
        self.assertEqual(mapping,{'A':'same','B':'same'})
        mapping['A']='changed'
        self.assertEqual(z['fit']['cell_type_classes']['A'],'same')

    def test_invalid(self):
        bad = [{}, {'A':'x'}, {'A':'x','B':'y','C':'z'}, {'A':'','B':'y'},
               {'A':'  ','B':'y'}, {'A':None,'B':'y'}, {'A':pd.NA,'B':'y'},
               {'A':np.nan,'B':'y'}, {'A':1,'B':'y'}, {'A':True,'B':'y'},
               {'A':['x'],'B':'y'}, {1:'x','B':'y'}, [('A','x'),('B','y')], 'x', False]
        for value in bad:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError,'cell_type_classes'):
                run(*fixture(),mode='doublet',cell_type_classes=value)
        for mode in ('full','multi'):
            with self.assertRaisesRegex(ValueError,'only in doublet'):
                run(*fixture(),mode=mode,cell_type_classes={'A':'A','B':'B'})


if __name__ == '__main__':
    unittest.main()
