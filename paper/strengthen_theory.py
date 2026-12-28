"""Deterministic follow-up on existing fixtures; no post-hoc filtering.

FrozenLake: all integer hard budgets 0..27, all four archived harm caps and
all five gain targets. Fixed prior grid denominator 8 plus uniform; 20
fixed cap values (including the relevant hazard-adjusted thresholds).
Branching: both archived horizons, budgets 0..16, denominator-4 prior grid
plus uniform, fixed six cap values. Symmetric: compare the quotient DP with
all stored exact values and validate additional worlds and risk settings.
"""
from __future__ import annotations
import csv,math,os,sys,time,itertools
import numpy as np
import cvxpy as cp
from scipy.special import rel_entr
from scipy.stats import binom
from scipy.optimize import brentq
import frozenlake_experiment as fl
from hard_budget_profiles import (
    bernoulli_laws, geometric_information, information_knapsack,
    specialist_affinity_bound, minimum_posterior, onset, overlap_profiles,
    profile_gain_upper, SymmetricProfile, priors_grid
)
from specialist_formula import specialist_bound,bernoulli_kl
from branching_fixture import branching_bank
from wide_transfer.adaptive_probe_columns import solve
from wide_transfer.decision_separation import Alternatives
from wide_transfer.protected_decision_frontier import Probe

OUT=fl.OUT
CAPS=(.01,.02,.025,.03125,.04,.05,.06,.0625,.07,.08,.1,.125,.15,.1875,.2,.21875,.25,1/3,.5,1.)
RHOS=(.04,.05,.07,.1)
ETAS=(.5,.6,.7,.8,.9)

def read(name):return list(csv.DictReader(open(os.path.join(OUT,name))))

def geometric_required(alt,laws,cost,rho,eta,T=100):
    """Uniform-prior affinity via the variational geometric information identity.
    Conic program minimizes the arithmetic average KL from a virtual release
    law; no probing tree is optimized. Return continuous and integer knapsack
    bounds (solver tolerance is subtracted before integer classification).
    """
    g,h,e,G=alt.gain,alt.harm,alt.exposure,alt.oracle_gain
    m,K=g.shape; q=cp.Variable((m,K),nonneg=True);u=cp.Variable(K,nonneg=True)
    constraints=[cp.sum(q,axis=1)==1,cp.sum(u)==1]
    for w in range(m):
        constraints += [q[w]@g[w]>=eta*G[w], q[w]@h[w]<=rho,q[w]@(h[w]-rho*e[w])<=0]
    value=cp.sum([cp.sum(cp.kl_div(u,q[w])) for w in range(m)])/m
    problem=cp.Problem(cp.Minimize(value),constraints)
    try: problem.solve(solver='CLARABEL')
    except cp.SolverError: problem.solve(solver='SCS',eps=1e-7,max_iters=100000)
    if problem.status not in ('optimal','optimal_inaccurate'):raise RuntimeError(problem.status)
    need=max(0.,float(problem.value))
    info=geometric_information(laws,np.ones(m)/m)
    knap=information_knapsack(info,cost,T)
    b=next((k for k in range(T+1) if knap[k]>=need-1e-7),None)
    return need/max(info/np.asarray(cost)),b

def budget_at(rows,rho,eta,key):
    return next((int(r['budget']) for r in rows if abs(r['rho']-rho)<1e-10 and r[key]>=eta-1e-7),None)

def fl_profiles():
    gain,harm,expo,G=fl.bank_arrays();alt=Alternatives(gain,harm,expo,G)
    laws=bernoulli_laws(fl.probe_laws());cost=fl.PROBE_COST
    unif=np.ones(3)/3; priors=[unif]+priors_grid(3,8)
    archived=read('fl_threshold_grid.csv')
    rows=[]
    for b in range(28):
        pr,states=overlap_profiles(laws,cost,b,priors,CAPS)
        single=[p for p in pr if np.allclose(p.weights,unif) and p.cap==1.]
        uniform=[p for p in pr if np.allclose(p.weights,unif)]
        for rho in RHOS:
            row=dict(budget=b,rho=rho,states=states,profiles=len(pr),
                     overlap=profile_gain_upper(gain,harm,expo,G,rho,single),
                     selective_uniform=profile_gain_upper(gain,harm,expo,G,rho,uniform),
                     selective_grid=profile_gain_upper(gain,harm,expo,G,rho,pr))
            assert row['selective_grid']<=row['selective_uniform']+1e-7<=row['overlap']+2e-7
            # Recompute the exact upper/lower at every integer budget, not just
            # the previously sampled multiples of three.
            opt=solve(alt,tuple(Probe(int(c),p) for c,p in zip(cost,laws)),b,rho)
            row['adaptive']=opt.lower;row['adaptive_upper']=opt.upper
            assert row['selective_grid']+1e-7>=opt.upper
            rows.append(row)
        print('FrozenLake',b,[round(r['selective_grid'],4) for r in rows[-4:]],flush=True)
    fl.write('hard_fl_frontiers.csv',rows)
    summary=[]
    for a in archived:
        rho=float(a['rho']);eta=float(a['eta']);old=float(a['joint_bound'])
        geo,geoint=geometric_required(alt,laws,cost,rho,eta)
        exact=budget_at(rows,rho,eta,'adaptive')
        assert exact==int(a['exact_adaptive_budget']),(a,exact)
        single=budget_at(rows,rho,eta,'overlap'); uni=budget_at(rows,rho,eta,'selective_uniform')
        grid=budget_at(rows,rho,eta,'selective_grid')
        assert max(geoint,grid,math.ceil(old-1e-7))<=exact
        summary.append(dict(rho=rho,eta=eta,joint_kl=old,joint_ceil=math.ceil(old-1e-7),
             geometric=geo,geometric_integer=geoint,overlap=single,selective_uniform=uni,
             selective_grid=grid,combined=max(geoint,grid,math.ceil(old-1e-7)),adaptive=exact))
    fl.write('hard_fl_thresholds.csv',summary)
    print('FrozenLake grid done',summary,flush=True)

def branching_profiles():
    archived=read('branching_bound_vs_exact.csv')
    rows=[]; summary=[]
    priors=[np.ones(3)/3]+priors_grid(3,4)
    for H in (12,24):
        alt,p=branching_bank(H);laws=bernoulli_laws(p);cost=[1]*3
        print('branch bank',H,alt.gain.shape,flush=True)
        for B in range(17):
            pr,states=overlap_profiles(laws,cost,B,priors,(.05,.1,.2,1/3,.5,1.))
            uni=[p for p in pr if np.allclose(p.weights,np.ones(3)/3)]
            single=[p for p in uni if p.cap==1.]
            row=dict(horizon=H,budget=B,rho=.05,states=states,profiles=len(pr),
                     overlap=profile_gain_upper(alt.gain,alt.harm,alt.exposure,alt.oracle_gain,.05,single),
                     selective_uniform=profile_gain_upper(alt.gain,alt.harm,alt.exposure,alt.oracle_gain,.05,uni),
                     selective_grid=profile_gain_upper(alt.gain,alt.harm,alt.exposure,alt.oracle_gain,.05,pr))
            # This also independently checks the exact reconstruction against
            # the old frontier rather than selecting a different bank.
            opt=solve(alt,tuple(Probe(1,p) for p in laws),B,.05)
            row['adaptive']=opt.lower;row['adaptive_upper']=opt.upper
            assert row['selective_grid']+1e-7>=opt.upper
            rows.append(row)
            print('branching',H,B,round(row['selective_grid'],4),round(opt.lower,4),flush=True)
        for a in archived:
            if int(a['horizon'])!=H:continue
            eta=float(a['target']);old=float(a['bound_probes']); rr=[r for r in rows if r['horizon']==H]
            exact=budget_at(rr,.05,eta,'adaptive');assert exact==int(a['exact_adaptive_probes']),(H,eta,exact,a)
            geo,gi=geometric_required(alt,laws,cost,.05,eta)
            grid=budget_at(rr,.05,eta,'selective_grid')
            summary.append(dict(horizon=H,eta=eta,joint_kl=old,joint_ceil=math.ceil(old-1e-7),geometric=geo,geometric_integer=gi,selective_grid=grid,combined=max(gi,grid,math.ceil(old-1e-7)),adaptive=exact))
    fl.write('hard_branch_frontiers.csv',rows);fl.write('hard_branch_thresholds.csv',summary)

def symmetric():
    archived={int(x['probes']):float(x['eta_lower']) for x in read('achievable_adaptive.csv')}
    rows=[];scaling=[]
    cases=[(3,T) for T in range(17)]+[(m,T) for m,T in ((4,4),(4,8),(4,12),(5,4),(5,8),(5,12),(6,4),(6,8),(6,12),(8,8),(10,8),(100,8),(1000,8))]
    for m,T in cases:
        S=SymmetricProfile(m,T,.15,.5)
        for rho in sorted(set((.025,.05,.1,1/(2*m)))):
            lo,hi,c,d,x=S.exact_frontier(rho)
            if rho==.05 and m==3 and T in archived:assert abs(lo-archived[T])<1e-7
            rows.append(dict(m=m,T=T,rho=rho,gain_lower=lo,gain_upper=hi,exposure=c,harm=d,mixture_weight=x,
                             onset=onset(m,rho,.15,.5),min_posterior=minimum_posterior(m,T,.15,.5)))
        scaling.append(dict(m=m,T=T,quotient_states=S.states,labelled_states=math.comb(T+2*m,2*m),
                            compression=math.comb(T+2*m,2*m)/S.states))
        print('symmetric',m,T,S.states,round(next(r['gain_lower'] for r in rows if r['m']==m and r['T']==T and r['rho']==.05),6),flush=True)
    fl.write('hard_symmetric_frontiers.csv',rows);fl.write('hard_symmetric_state_counts.csv',scaling)
    thresholds=[]
    r=[x for x in rows if x['m']==3 and x['rho']==.05]
    for eta in (.5,.6,.7,.8,.9,.95):
        old=specialist_bound(3,eta,.05,.15,.5)
        geo=specialist_affinity_bound(3,eta,.05,.15,.5)
        exact=next(x['T'] for x in r if x['gain_lower']>=eta)
        thresholds.append(dict(eta=eta,joint_kl=old,joint_ceil=math.ceil(old-1e-7),geometric=geo,geometric_ceil=math.ceil(geo-1e-7),selective_exact=exact))
        assert max(math.ceil(old-1e-7),math.ceil(geo-1e-7))<=exact
    fl.write('hard_symmetric_thresholds.csv',thresholds)
    # Exact simple repeated-probe test (binary overlap) and Chernoff exponent
    # comparison on the headline specialist instance.
    p1,p0=.15,.5; q=brentq(lambda p:bernoulli_kl(p,p1)-bernoulli_kl(p,p0),p1,p0)
    C=bernoulli_kl(q,p1);rr=[]
    for T in (1,2,4,8,16,32,64,128,256):
        x=np.arange(T+1)
        error=np.minimum(binom.pmf(x,T,p1),binom.pmf(x,T,p0)).sum()/3
        rr.append(dict(T=T,harm_repeated=error,C=C,error_exponent=-math.log(3*error)/T))
    fl.write('hard_chernoff.csv',rr)

if __name__=='__main__':
    what=sys.argv[1:] or ['symmetric','fl','branching']
    if 'symmetric' in what:symmetric()
    if 'fl' in what:fl_profiles()
    if 'branching' in what:branching_profiles()
