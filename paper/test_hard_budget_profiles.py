import os,sys,math,itertools
from functools import lru_cache
import numpy as np
sys.path.insert(0,os.path.dirname(__file__))
sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..'))
from hard_budget_profiles import *
from wide_transfer.decision_separation import Alternatives
from wide_transfer.adaptive_probe_columns import solve

def bank(m,p1=.15,p0=.5):
    g=np.c_[np.zeros(m),np.ones((m,m))-2*np.eye(m)]
    h=(g<0).astype(float); e=np.c_[np.zeros(m),np.ones((m,m))]
    p=np.full((m,m),p0);np.fill_diagonal(p,p1)
    return g,h,e,p

def brute(laws,cost,B,v,t):
    """Separate direct recursion on unnormalized likelihoods, not H or quotient."""
    def f(x,b):
        x=np.array(x)
        ans=min(t*x.sum(),x[v>0].min())
        for p,c in zip(laws,cost):
            if c<=b:ans=min(ans,sum(f(x*p[:,j],b-c) for j in range(p.shape[1])))
        return ans
    return f(np.asarray(v),B)

def test_profile_bruteforce():
    _,_,_,p=bank(3); laws=bernoulli_laws(p);v=np.array([.5,.3,.2]);cost=[1,2,1]
    for r in (.05,.2,1.):
        a,_=overlap_profiles(laws,cost,3,[v],[r])
        assert abs(a[0].risk-brute(laws,cost,3,v,r))<1e-12

def test_exact_frontier():
    for m in (3,4):
        g,h,e,p=bank(m); laws=bernoulli_laws(p);cost=[1]*m
        for T in (0,1,2,4,6):
            S=SymmetricProfile(m,T,.15,.5)
            for rho in (.025,.05,.15):
                lo,hi,c,d,_=S.exact_frontier(rho)
                ad=solve(Alternatives(g,h,e,np.ones(m)),tuple(Probe(1,x) for x in laws),T,rho)
                assert abs(ad.lower-lo)<1e-7 and hi-lo<=1e-8+1e-12
                assert d<=rho*c+1e-10
                assert (c>1e-10)==(T>=onset(m,rho,.15,.5))

def test_onset_asymmetry():
    for p1,p0 in ((.15,.5),(.99,.4),(.05,.4),(.5,.15)):
        for m in (3,4):
            for T in range(4):
                S=SymmetricProfile(m,T,p1,p0)
                brute_p=S.minimum[-1].min()
                assert abs(brute_p-minimum_posterior(m,T,p1,p0))<1e-12

def test_affinity_formula():
    assert abs(specialist_affinity_bound(3,.8,.05,.15,.5)-4.839714330975012)<1e-9
    for v in (.3,.5):
        _,_,_,p=bank(3);laws=bernoulli_laws(p)
        weights=np.array([v,(1-v)/2,(1-v)/2]); info=geometric_information(laws,weights)
        knap=information_knapsack(info,[1,2,3],6)
        for b in range(7):
            brute=max(np.dot(info,n) for n in itertools.product(range(7),repeat=3) if np.dot(n,[1,2,3])<=b)
            assert abs(brute-knap[b])<1e-12
