"""Compare separate source features and supported relative-order features."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_json
from wide_transfer import acquired_readout_roles as readout
from wide_transfer import compact_readout_development as compact
from wide_transfer import composable_effect_external_panel as new
from wide_transfer import contextual_readout_contrasts as context
from wide_transfer import pooled_source_window_development as pooled
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.history_repair_study import tuples

DRAWS=tuple(range(1969600,1969608))
ORIGINAL_FIT, ORIGINAL_RESTORE=context.fit,context.restore
TAG='relative_report_order'


def rank_class(histories,alphabets,directions):
    if not all(histories):
        return 2
    ranks=[]
    for history,alphabet,sign in zip(histories,alphabets,directions,strict=True):
        rank={token:index for index,token in enumerate(alphabet)}
        value=mean(rank[entry.token]/(len(alphabet)-1) for entry in history)
        ranks.append(value if sign==1 else 1.-value)
    gap=ranks[1]-ranks[0]
    return int(gap>1e-10)-int(gap < -1e-10)


@dataclass(frozen=True)
class Contrast:
    mode: str
    alignment: dict
    coefficients: dict
    decisions: dict
    alphabets: tuple

    def choose(self,cue,histories):
        _, first, second=self.mode.split(':')
        relation=rank_class(histories,self.alphabets,(int(first),int(second)))
        best=max(((self.coefficients.get((command,(cue,relation)),0.),command)
                  for command in self.decisions.get(cue,())),default=(0.,None))
        return best[1] if best[0]>.002 else None


def fit_linear(inputs,values):
    center=inputs.mean(axis=0)
    offset=values.mean()
    matrix=inputs-center
    weights=np.linalg.solve(matrix.T@matrix + context.PENALTY*np.eye(inputs.shape[1]), matrix.T@(values-offset))
    return center,offset,weights


def comparison_fit(samples,roles,*,mode):
    if len(roles)!=2 or min(len(role.tokens) for role in roles)<2:
        return ORIGINAL_FIT(samples,roles,mode=mode)
    alphabets=tuple(role.tokens for role in roles)
    selectors=[]
    pay=np.asarray([raw for raw,_ in samples],dtype=float)
    available=defaultdict(set)
    for directions in product((1,-1),repeat=2):
        encodings=[]
        for _,visits in samples:
            tally=Counter()
            for visit in visits:
                relation=rank_class(visit.readings,alphabets,directions)
                tally[visit.command,(visit.cue,relation)]+=1
                available[visit.cue].add(visit.command)
            encodings.append(tally)
        keys=tuple(sorted(set().union(*encodings)))
        if not keys:
            return ORIGINAL_FIT(samples,roles,mode=mode)
        data=np.asarray([[row[key] for key in keys] for row in encodings],dtype=float)
        error=0.
        for side in range(2):
            center,offset,weights=fit_linear(data[side::2],pay[side::2])
            prediction=(data[1-side::2]-center)@weights+offset
            error+=float(np.mean((prediction-pay[1-side::2])**2))
        selectors.append((error,directions,data,keys))
    _,directions,data,keys=min(selectors,key=lambda item:item[0])
    _,_,weights=fit_linear(data,pay)
    label=f'{TAG}:{directions[0]}:{directions[1]}'
    decisions={cue:tuple(sorted(actions)) for cue,actions in available.items() if len(actions)>=2}
    return Contrast(label,{},dict(zip(keys,map(float,weights),strict=True)),decisions,alphabets)


def restore(reference,rules,*,evidence=False):
    ((tag,mode,codes,passive,markers,alignment,weights),empty),*decisions=tuples(rules)
    if not mode.startswith(TAG):
        return ORIGINAL_RESTORE(reference,rules,evidence=evidence)
    if tag!=context.TAG or empty or alignment or len(codes)!=2:
        raise ValueError('a comparison needs the two checked report roles')
    roles=tuple(readout.Role(*code) for code in codes)
    actor=Contrast(mode,{},dict(weights),dict(decisions),tuple(role.tokens for role in roles))
    return DeadlineController(context.ContextualReadouts(reference,roles,frozenset(passive),markers,
                                                        actor.choose,actor.decisions,evidence=evidence))


def case(identity):
    method,law,draw=identity
    fitter=comparison_fit if method=='relative_order' else ORIGINAL_FIT
    with (patch.object(compact,'modern',new),patch.object(compact,'shared_roles',pooled.pooled_roles),
          patch.object(compact.readout,'FIT_RESETS',40),patch.object(context,'fit',fitter),
          patch.object(context,'restore',restore)):
        result=compact.trial(('current',law,draw,True,'scoped'))
    return dict(result,method=method)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    with ProcessPoolExecutor(max_workers=3) as pool:
        write_json(args.output,list(pool.map(case,product(('pooled','relative_order'),compact.LAWS,DRAWS))))
