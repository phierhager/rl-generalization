"""Small regressions for the extended formula and stronger comparator."""
import math
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from specialist_formula import specialist_bound
import final_validation as fv
import frozenlake_experiment as fl
import numpy as np

def test_full_domain():
    assert math.isinf(specialist_bound(3,.8,0,.15,.5))
    assert math.isinf(specialist_bound(3,1,.05,.15,.5))
    assert specialist_bound(3,0,0,.15,.5)==0
    assert specialist_bound(20,.8,.05,.15,.5)==0
    assert specialist_bound(20,.95,.05,.15,.5)>0
    assert abs(specialist_bound(3,.8,.05,.15,.5,16)-50.317645958592095)<1e-6
    assert specialist_bound(3,.95,.05,.15,.5)>specialist_bound(3,.9,.05,.15,.5)

def test_mixed_fixed():
    for b in (0,6,9,18):
        d=fv.mixed_design(b,.05)
        det=fl.nonadaptive_best(.05,b)[0]
        ad=fl.exact_adaptive(.05,[b])[0]
        assert det<=d[0]+1e-7<=ad+2e-7
        assert np.allclose(d[-1].sum(1),1)
        assert all(np.dot(n,fl.PROBE_COST)<=b for n in d[3])

def test_exported_rule():
    d=fl.exact_adaptive_policy(18,.04)
    q=fl.exact_policy_release(d[1],d[4])
    g,h,c=fl.exact_release_metrics(q)
    assert abs(g-d[0])<1e-8 and h<=.04+1e-8 and c<=.04+1e-8
