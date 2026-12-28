"""Independent check (cvxpy, no repo solver) of the joint probe-charge lower bound
for the three-specialist fixture: min B s.t. release laws q_i are feasible and
KL(q_i||q_j) <= sum_a n_ia KL(P_ia||P_ja), sum_a c_a n_ia <= B (relaxation)."""
import numpy as np, cvxpy as cp
W=3; c=16.
gain=np.c_[np.zeros(3), np.ones((3,3))-2*np.eye(3)]   # retreat + 3 specialists
harm=(gain<0).astype(float); expo=np.c_[np.zeros(3), np.ones((3,3))]
succ=np.full((3,3),.5)-.35*np.eye(3)                  # succ[world, probe]
def kl(p,r): return p*np.log(p/r)+(1-p)*np.log((1-p)/(1-r))
def bound(eta):
    q=[cp.Variable(4,nonneg=True) for _ in range(W)]
    n=cp.Variable((W,3),nonneg=True); B=cp.Variable()
    cons=[]
    for i in range(W):
        cons+=[cp.sum(q[i])==1, q[i]@gain[i]>=eta, q[i]@harm[i]<=.05,
               q[i]@(harm[i]-.05*expo[i])<=0, c*cp.sum(n[i])<=B]
        for j in range(W):
            if i!=j:
                info=np.array([kl(succ[i,a],succ[j,a]) for a in range(3)])
                cons.append(cp.sum(cp.kl_div(q[i],q[j])+q[j]-q[i])<=n[i]@info)  # KL(q_i||q_j)
    cp.Problem(cp.Minimize(B),cons).solve()
    return B.value
for eta in (.8,.9): print(eta, bound(eta))
