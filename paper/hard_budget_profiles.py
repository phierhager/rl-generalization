"""Finite-hard-budget information profiles and symmetric specialist certificates.

No learning or target selection takes place in these functions: the probes,
worlds, costs, and bank are inputs. Full-support finite observation laws are
required. Geometric certificates also apply to any finite alphabet.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.special import logsumexp

from wide_transfer.adaptive_probe_columns import ProtectedHistories
from wide_transfer.protected_decision_frontier import Probe


def _validate(laws, costs, budget):
    if not isinstance(budget, (int, np.integer)) or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    laws = tuple(np.asarray(p, float) for p in laws)
    if not laws or len(laws) != len(costs):
        raise ValueError("provide one positive integer cost per probe")
    m = laws[0].shape[0]
    if any(p.ndim != 2 or p.shape[0] != m or np.any(p <= 0)
           or not np.allclose(p.sum(1), 1.) for p in laws):
        raise ValueError("finite full-support probability tables required")
    if any(int(c) != c or c <= 0 for c in costs):
        raise ValueError("positive integer costs required")
    return laws, tuple(int(c) for c in costs)


def bernoulli_laws(p):
    p = np.asarray(p, float)
    return tuple(np.column_stack((p[:, j], 1 - p[:, j])) for j in range(p.shape[1]))


def geometric_information(laws, weights):
    v = np.asarray(weights, float)
    if np.any(v < 0) or not np.isclose(v.sum(), 1.):
        raise ValueError("weights must be a probability vector")
    return np.maximum(0., [-logsumexp(v @ np.log(p)) for p in laws])


def information_knapsack(information, costs, budget):
    """Max accumulated information over integer-cost schedules, including stopping."""
    dp = np.zeros(budget + 1)
    for b in range(1, budget + 1):
        dp[b] = max(dp[b - 1], *(dp[b - c] + v for c, v in zip(costs, information) if c <= b)) if any(c <= b for c in costs) else dp[b - 1]
    return dp


def specialist_affinity_bound(m, eta, rho, p1, p0):
    """Full-world, equal-weight geometric lower bound in unit probes."""
    if eta == 0:
        return 0.
    if rho == 0 or eta == 1:
        return math.inf
    t = min(rho, 1 / m, (1 - eta) / 2)
    if t >= 1 / m:
        return 0.
    c = eta / (1 - 2 * t)
    a = m * (t * ((1 - t) / (m - 1)) ** (m - 1)) ** (1 / m)
    info = -math.log(p1 ** (1/m) * p0 ** (1-1/m)
                     + (1-p1) ** (1/m) * (1-p0) ** (1-1/m))
    return -math.log1p(-c * (1 - a)) / info


def minimum_posterior(m, T, p1, p0):
    """Smallest posterior of any world attainable by any T-query history."""
    ratio = (p1/p0, (1-p1)/(1-p0))
    log_l, log_u = math.log(min(ratio)), math.log(max(ratio))
    # Stable even for large T.
    z1 = math.log(m-1) - T * log_l
    z2 = np.logaddexp(T * log_u, math.log(m-2))
    return float(np.exp(-np.logaddexp(0., max(z1, z2))))


def onset(m, rho, p1, p0):
    """Exact minimum hard query count admitting any positive reliable gain."""
    if rho == 0:
        return math.inf
    if rho >= 1/m:
        return 0
    if not 0 < rho < 1/m:
        raise ValueError("invalid risk")
    ratio = (p1/p0, (1-p1)/(1-p0))
    l,u = min(ratio), max(ratio)
    # candidate formula followed by exact float-boundary correction.
    T = max(0, min(math.ceil(math.log((1-rho)/(rho*(m-1)))/(-math.log(l))),
                   math.ceil(math.log((1-rho)/rho-(m-2))/math.log(u))))
    while T > 0 and minimum_posterior(m,T-1,p1,p0) <= rho*(1+1e-12):
        T -= 1
    while minimum_posterior(m,T,p1,p0) > rho*(1+1e-12):
        T += 1
    return T


@dataclass(frozen=True)
class Profile:
    weights: np.ndarray
    cap: float
    risk: float


def overlap_profiles(laws, costs, budget, weights, caps, *, batch=64):
    """Minimum transcript capped-overlap risks (one probe-only state graph).

    Priors may assign zero mass to some worlds; the minimum uses only positive
    coordinates. The cap is the constant penalty paid for retreat. All
    policies, gains, and harm tolerances are deliberately absent.
    """
    laws, costs = _validate(laws, costs, budget)
    m = laws[0].shape[0]
    H = ProtectedHistories(tuple(Probe(c, p) for c, p in zip(costs, laws)), m, budget)
    pairs = [(np.asarray(v,float),float(t)) for v in weights for t in caps]
    if any(v.shape != (m,) or np.any(v<0) or not np.isclose(v.sum(),1.)
           or not np.any(v>0) or t<0 for v,t in pairs):
        raise ValueError("probability priors and nonnegative caps required")
    out = []
    for at in range(0,len(pairs),batch):
        group = pairs[at:at+batch]
        vals = []
        for v,t in group:
            weighted = H.density*v
            vals.append(np.minimum(weighted[:,v>0].min(axis=1), t*weighted.sum(axis=1)))
        value = np.column_stack(vals)
        for states in reversed(H.states):
            for span in H.spans:
                child = H.children[states,span]
                ok = child[:,0]>=0
                if ok.any():
                    pred = H.predictive[states[ok],span]
                    query = (value[child[ok]] * pred[:,:,None]).sum(1)
                    value[states[ok]] = np.minimum(value[states[ok]],query)
        out.extend(Profile(v,t,float(r)) for (v,t),r in zip(group,value[0]))
    return out, len(H.density)


def profile_gain_upper(gain, harm, exposure, oracle, rho, profiles, *, slack=1e-10):
    """Bank-only LP upper bound: a positive homogeneous concave data-processing
    inequality per profile, with conservative rounding of its numerical RHS.
    """
    m,K=gain.shape
    it=m*K; n=it+1+len(profiles)*K
    rows=[]; cols=[]; vals=[]; rhs=[]
    def add(entries, bound):
        j=len(rhs);rhs.append(bound)
        for i,v in entries:
            if v:rows.append(j);cols.append(i);vals.append(v)
    for w in range(m):
        add([(w*K+k,-gain[w,k]/oracle[w]) for k in range(K)]+[(it,1.)],0.)
        add([(w*K+k,harm[w,k]) for k in range(K)],rho)
        add([(w*K+k,harm[w,k]-rho*exposure[w,k]) for k in range(K)],0.)
    for j,p in enumerate(profiles):
        start=it+1+j*K
        for k in range(K):
            add([(start+k,1.)]+[(w*K+k,-p.cap*p.weights[w]) for w in range(m)],0.)
            for w in np.flatnonzero(p.weights>0):
                add([(start+k,1.),(w*K+k,-p.weights[w])],0.)
        add([(start+k,-1.) for k in range(K)],-(max(0.,p.risk-slack)))
    A=coo_matrix((vals,(rows,cols)),shape=(len(rhs),n)).tocsr()
    eq=coo_matrix((np.ones(m*K),(np.repeat(np.arange(m),K),np.arange(m*K))),shape=(m,n)).tocsr()
    obj=np.zeros(n);obj[it]=-1
    ans=linprog(obj,A_ub=A,b_ub=rhs,A_eq=eq,b_eq=np.ones(m),bounds=(0,1),method='highs',
                options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
    if not ans.success:
        raise RuntimeError(ans.message)
    # Correct numerical dual infeasibility using box constraints. The
    # minimization dual lower bound gives an upper bound on eta.
    y=np.minimum(ans.ineqlin.marginals,0.)
    z=ans.eqlin.marginals
    residual=obj-A.T@y-eq.T@z
    lower=float(y@np.asarray(rhs)+z.sum()+np.minimum(residual,0.).sum())
    if lower>ans.fun+1e-8:
        raise RuntimeError("invalid LP certificate")
    return min(1.,max(0.,-lower+1e-8))


class SymmetricProfile:
    """Permutation-quotient DP: exact selective avoidance profile for m
    specialists with equal-cost Bernoulli probes. A state is a sorted multiset
    of (success, failure) counts, not a labelled world history.
    """
    def __init__(self,m,T,p1,p0):
        self.m,self.T,self.p1,self.p0=m,T,p1,p0
        # Omit zero-count worlds from the state; their multiplicity is
        # implicit in m. For a fixed horizon T, the graph and number of
        # distinct actions no longer grow with m once m >= T+1.
        self.levels=[[()]]
        self.children=[]
        self.predictive=[]
        self.minimum=[]
        l1=math.log(p1/p0);l0=math.log((1-p1)/(1-p0))
        for t in range(T+1):
            lev=self.levels[t]
            minimum=np.empty(len(lev))
            nxt=[];index={}; options=[]
            for i,s in enumerate(lev):
                nz=len(s); zeros=m-nz
                raw=np.asarray([l1*a+l0*b for a,b in s])
                logden=logsumexp(np.r_[raw,math.log(zeros)] if zeros else raw)
                minlog=min(float(raw.min()) if nz else math.inf,0. if zeros else math.inf)
                minimum[i]=math.exp(minlog-logden)
                if t==T:continue
                choices=[]
                # Every pair value defines a single action orbit. Include
                # an unqueried world only when its multiplicity is positive.
                for ab in sorted(set(s)|({(0,0)} if zeros else set())):
                    a,b=ab; posterior=math.exp(l1*a+l0*b-logden)
                    py=p0+(p1-p0)*posterior
                    base=list(s)
                    if ab!=(0,0):base.remove(ab)
                    kids=[]
                    for y in (0,1):
                        z=tuple(sorted(base+[(a+y,b+1-y)]))
                        j=index.get(z)
                        if j is None:
                            j=len(nxt);index[z]=j;nxt.append(z)
                        kids.append(j)
                    choices.append((kids,py))
                options.append(choices)
            self.minimum.append(minimum)
            if t==T:break
            width=max(map(len,options))
            children=np.full((len(lev),width,2),-1,dtype=np.int32)
            pred=np.zeros((len(lev),width))
            for i,choices in enumerate(options):
                for j,(kids,py) in enumerate(choices):
                    children[i,j]=kids;pred[i,j]=py
            self.children.append(children);self.predictive.append(pred);self.levels.append(nxt)
        self.states=sum(map(len,self.levels))

    def solve_cap(self,r):
        """Return minimum risk and the associated deploy/harm probabilities."""
        p=self.minimum[-1]
        deploy=(p<=r).astype(float);harm=deploy*p
        val=np.minimum(p,r)
        for c,py in zip(reversed(self.children),reversed(self.predictive)):
            ip=py;im=1-py
            score=np.where(c[:,:,0]>=0,im*val[c[:,:,0]]+ip*val[c[:,:,1]],np.inf)
            a=score.argmin(1); ix=np.arange(len(a)); child=c[ix,a]
            p=ip[ix,a]
            val=score[ix,a]
            deploy=(1-p)*deploy[child[:,0]]+p*deploy[child[:,1]]
            harm=(1-p)*harm[child[:,0]]+p*harm[child[:,1]]
        result=(float(val[0]),float(deploy[0]),float(harm[0]))
        if abs(result[0]-(r*(1-result[1])+result[2]))>1e-10:
            raise RuntimeError("DP risk and exported moments disagree")
        return result

    def exact_frontier(self,rho,tol=1e-8):
        """Matching primal mixture and scalar dual certificate."""
        if rho==0:
            return 0.,0.,0.,0.,0.
        def evaluate(mu):
            r=(1+mu*rho)/(2+mu)
            loss,c,d=self.solve_cap(r)
            return c,d,(1+mu*rho)-(2+mu)*loss, d-rho*c
        l=evaluate(0.)
        if l[3]<=1e-14:
            return l[0]-2*l[1],l[2],l[0],l[1],0.
        a,b=0.,1.;upper=l[2]
        while True:
            h=evaluate(b);upper=min(upper,h[2])
            if h[3]<=1e-14:break
            b*=2
            if b>1e12:raise RuntimeError("could not bracket selective-risk dual")
        for _ in range(100):
            # Weight of the risk-infeasible endpoint in a feasible mixture.
            x=max(0.,min(1.,-h[3]/(l[3]-h[3]))) if l[3]>h[3] else 0.
            c=x*l[0]+(1-x)*h[0];d=x*l[1]+(1-x)*h[1]
            lower=c-2*d
            if upper-lower<=tol:
                if d-rho*c>1e-10 or lower-upper>1e-9:
                    raise RuntimeError("invalid primal/dual bracket")
                return max(0.,lower),max(lower,upper),c,d,x
            mu=(a+b)/2;mid=evaluate(mu);upper=min(upper,mid[2])
            if mid[3]>1e-14:a=mu;l=mid
            else:b=mu;h=mid
        raise RuntimeError("selective-risk primal/dual bracket did not converge")


def priors_grid(m, denominator):
    return [np.array(x,float)/denominator for x in itertools.product(range(denominator+1),repeat=m)
            if sum(x)==denominator and np.count_nonzero(x)>1]
