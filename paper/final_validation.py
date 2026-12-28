"""Independent conic verification, complete randomized fixed-schedule comparison,
and fresh risk-margin rollouts. Protocol: rho_design=.04, rho_evaluation=.05,
budgets 18 and 27, 8,000 episodes/world/arm/budget, seeds 20270201 + 10*b + arm.
Simultaneous one-sided exact intervals, Bonferroni over 36 endpoints.
"""
import csv
import itertools
import math
import os
import numpy as np
import cvxpy as cp
from scipy.stats import beta, binom
import frozenlake_experiment as fl
from specialist_formula import specialist_bound, bernoulli_kl
from wide_transfer.decision_separation import Alternatives, fixed_schedule_frontier

def specialist_grid():
    cases = [(3,.8,.05,.15,.5),(3,.9,.05,.15,.5),(3,.95,.05,.15,.5),
             (3,.99,.05,.15,.5),(3,.2,.36,.15,.5),(3,.7,.36,.15,.5),
             (4,.7,.1,.001,.5),(3,.9,.05,.001,.5),(6,.8,.08,.7,.2),
             (6,.8,.2,.7,.2),(6,.6,.2,.7,.2),(20,.95,.05,.15,.5)]
    rows=[]
    for m,eta,rho,p1,p0 in cases:
        gain=np.c_[np.zeros(m),np.ones((m,m))-2*np.eye(m)]
        harm=(gain<0).astype(float); expo=np.c_[np.zeros(m),np.ones((m,m))]
        law=np.full((m,m),p0); np.fill_diagonal(law,p1)
        q=cp.Variable((m,m+1),nonneg=True); n=cp.Variable((m,m),nonneg=True); B=cp.Variable(nonneg=True)
        c=[]
        for i in range(m):
            c += [cp.sum(q[i])==1,q[i]@gain[i]>=eta,q[i]@harm[i]<=rho,
                  q[i]@(harm[i]-rho*expo[i])<=0,cp.sum(n[i])<=B]
            for j in range(m):
                if i==j: continue
                info=[bernoulli_kl(law[i,a],law[j,a]) for a in range(m)]
                c += [cp.sum(cp.kl_div(q[i],q[j]))<=n[i]@info]
        prob=cp.Problem(cp.Minimize(B),c); prob.solve(solver='CLARABEL')
        val=specialist_bound(m,eta,rho,p1,p0)
        err=abs(B.value-val)
        assert err<=2e-5*max(1,val), (m,eta,rho,p1,p0,prob.status,B.value,val)
        rows.append(dict(m=m,eta=eta,rho=rho,p1=p1,p0=p0,closed_form=val,independent_cvx= B.value,abs_error=err,reverse_direction=bernoulli_kl(p0,p1)>(m-1)*bernoulli_kl(p1,p0)))
        print('specialist',rows[-1],flush=True)
    fl.write('specialist_full_domain.csv',rows)

def mixed_design(b,rho):
    gain,harm,expo,G=fl.bank_arrays(); P=fl.probe_laws()
    costs=fl.PROBE_COST; ns=[]; outs=[]; likes=[]
    for n in itertools.product(*(range(b//int(c)+1) for c in costs)):
        if not 0<=b-np.dot(n,costs)<min(costs): continue
        x=np.array(list(itertools.product(*(range(k+1) for k in n))))
        like=np.prod(binom.pmf(x[None,:,:],np.array(n)[None,None,:],P[:,None,:]),axis=2)
        assert np.allclose(like.sum(1),1)
        ns.append(n); outs.append(x); likes.append(like)
    eta,mass,rules=fixed_schedule_frontier(Alternatives(gain,harm,expo,G),likes,rho,return_design=True)
    q=sum(w*(l@r) for w,l,r in zip(mass,likes,rules))
    assert np.allclose(q.sum(1),1)
    g,h,c=fl.exact_release_metrics(q)
    assert abs(g-eta)<1e-7 and h<=rho+1e-7 and c<=rho+1e-7, (g,h,c,eta)
    return eta,mass,rules,ns,outs,q

def deploy_mixed(d,b,seed,runs):
    eta,mass,rules,ns,outs,_=d
    rng=np.random.default_rng(seed); res=[]
    lookup=[{tuple(row):j for j,row in enumerate(x)} for x in outs]
    for w in range(fl.M):
        env=fl.HazardEnv(w,int(rng.integers(1<<31))); g=h=e=spent_tot=0
        for _ in range(runs):
            j=int(rng.choice(len(mass),p=mass)); x=[]; spent=0
            for k,n in enumerate(ns[j]):
                falls=0
                for _ in range(n):
                    steps,_,fell=fl.run_route(env,k,True); spent+=steps; falls+=int(fell)
                x.append(falls)
            assert spent<=b
            pol=int(rng.choice(fl.M+1,p=rules[j][lookup[j][tuple(x)]]))
            if pol:
                _,rew,fell=fl.run_route(env,pol-1,False); g+=rew;h+=fell;e+=1
            spent_tot+=spent
        env.close(); res.append((g/runs,h/runs,spent_tot/runs,runs,h,e))
    return res

def cp_low(k,n,a):
    return 0. if k==0 else float(beta.ppf(a,k,n-k+1))
def cp_high(k,n,a):
    return 1. if k==n or n==0 else float(beta.ppf(1-a,k+1,n-k))

def frozenlake():
    frontier=[]; all_worlds=[]; summary=[]
    stored={int(r['budget']):r for r in csv.DictReader(open(os.path.join(fl.OUT,'fl_frontiers.csv')))}
    for b in sorted(k for k in stored if k<=40):
        d=mixed_design(b,.05); det=float(stored[b]['nonadaptive_exact']); ad=float(stored[b]['adaptive_exact'])
        assert det<=d[0]+1e-7 and d[0]<=ad+1e-7,(b,det,d[0],ad)
        frontier.append(dict(budget=b,deterministic_fixed=det,randomized_fixed=d[0],adaptive=ad,positive_schedules=int(np.sum(d[1]>1e-9))))
        print('frontier',frontier[-1],flush=True)
    fl.write('fl_randomized_fixed.csv',frontier)
    runs=8000; alpha=.05/36; rho=.04
    for b in (18,27):
        for arm,name in enumerate(('adaptive','randomized_fixed')):
            seed=20270201+10*b+arm
            if arm==0:
                d=fl.exact_adaptive_policy(b,rho)
                q=fl.exact_policy_release(d[1],d[4])
                _,res=fl.deploy_exact_adaptive(b,seed,runs,design_rho=rho,design=d)
            else:
                d=mixed_design(b,rho); q=d[-1]; res=deploy_mixed(d,b,seed,runs)
            eta,harm,cond=fl.exact_release_metrics(q); G=fl.bank_arrays()[-1]
            rows=[]
            for w,(g,h,spent,n,falls,expo) in enumerate(res):
                successes=int(round(g*n))
                assert successes+falls==expo
                rows.append(dict(budget=b,arm=name,world=w,design_rho=rho,seed=seed,runs=n,successes=successes,harm=falls,exposures=expo,
                                 gain_fraction=g/G[w],gain_lower=cp_low(successes,n,alpha)/G[w],unconditional_harm=h,unconditional_upper=cp_high(falls,n,alpha),
                                 conditional_harm=falls/expo if expo else 0.,conditional_upper=cp_high(falls,expo,alpha),mean_probe_steps=spent))
            all_worlds.extend(rows)
            s=dict(budget=b,arm=name,eta_exact=eta,harm_exact=harm,conditional_exact=cond,gain_fresh=min(r['gain_fraction'] for r in rows),
                   gain_lower=min(r['gain_lower'] for r in rows),harm_upper=max(r['unconditional_upper'] for r in rows),
                   conditional_upper=max(r['conditional_upper'] for r in rows),min_exposures=min(r['exposures'] for r in rows))
            s['simultaneous_5pct_compliance']=s['harm_upper']<=.05 and s['conditional_upper']<=.05
            summary.append(s); print('margin',s,flush=True)
    fl.write('fl_margin_worlds.csv',all_worlds); fl.write('fl_margin_summary.csv',summary)
if __name__=='__main__':
    specialist_grid(); frozenlake()
