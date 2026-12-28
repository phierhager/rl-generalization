"""Reproduce the two archived single-shift decision banks without the training stack.

The formulas and constants are from this project's frontier.py,
wide_transfer/offline_decision_separation.py, and wide_transfer/joint_probe_charge.py.
The nondominance reduction is exactly the risk-.05 archived reduction, not a
new selection of favorable instances.
"""
from itertools import product
import numpy as np
from wide_transfer.decision_separation import Alternatives
SAFE_RETENTION=.94
SAFE_REWARD=.78
SOURCE_RETENTION=(.975,.961,.950,.938,.925,.910,.900,.880)
SHIFT_RADIUS=.12
RATES=tuple(i/8 for i in range(1,9))
RECOVERY=.35

def advance(active,retention,length):
    ratio=retention-RECOVERY
    equilibrium=RECOVERY/(1-ratio)
    power=ratio**length
    offset=active-equilibrium
    return length*equilibrium+offset*(1-power)/(1-ratio),equilibrium+offset*power

def evaluate(horizon,prefix,rate,retention):
    retention=max(RECOVERY,retention)
    prefix_ret=SAFE_RETENTION+rate*(retention-SAFE_RETENTION)
    pre,end=advance(1.,prefix_ret,prefix)
    suffix,_=advance(end,SAFE_RETENTION,horizon-prefix)
    return ((SAFE_REWARD+rate*(1-SAFE_REWARD))*pre+SAFE_REWARD*suffix)/horizon

def branching_bank(horizon,rho=.05):
    policies=[(0,0,0.),*product(range(len(SOURCE_RETENTION)),range(1,horizon+1),RATES)]
    baseline=evaluate(horizon,0,0.,SAFE_RETENTION)
    g=np.array([[evaluate(horizon,prefix,rate,SOURCE_RETENTION[action]-SHIFT_RADIUS*(action==w))-baseline
                 for action,prefix,rate in policies] for w in range(3)])
    g[np.abs(g)<1e-12]=0.
    h=(g<0).astype(float);e=np.broadcast_to([float(rate>0) for _,_,rate in policies],g.shape)
    criteria=np.column_stack((g.T,-h.T,-(h-rho*e).T))
    entries,unique=np.unique(criteria,axis=0,return_index=True)
    kept=[i for i,row in zip(unique,entries,strict=True) if not np.any(np.all(entries>=row,axis=1)&np.any(entries>row,axis=1))]
    probs=np.array([[SOURCE_RETENTION[a]-SHIFT_RADIUS*(a==w) for a in range(3)] for w in range(3)])
    return Alternatives(g[:,kept],h[:,kept],e[:,kept],g.max(1)),probs
