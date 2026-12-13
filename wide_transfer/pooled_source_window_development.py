"""Compare testing every report symbol separately and checking a producer's delay window."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_json
from wide_transfer import acquired_readout_roles as readout
from wide_transfer import compact_readout_development as compact
from wide_transfer import observed_effect_external_tasks as tasks
from wide_transfer import persistent_event_feedback as event
from wide_transfer import source_scoped_readout_development as scoped


ORIGINAL_UPDATE=tasks.LateSpecificationSampling.update
DRAWS=tuple(range(1969400,1969408))


def jitter(task, command, regime, active):
    tick=task.age%tasks.PERIOD
    used=task.permits
    ORIGINAL_UPDATE(task,command,regime,active)
    if used!=task.permits and used>task.permits and tick in (0,3,6,9,12,15):
        delay=2 if regime=='dynamics' and active else 1
        report=task.reports.pop(task.age+delay)
        offset=1+int(task.noise[task.age]>.50)
        task.reports[task.age+offset]=report


def pooled_roles(episodes, passive, commands, minimum_effect):
    folds=[]
    for fold in range(3):
        opportunities, received, reported = Counter(), Counter(), defaultdict(Counter)
        for trial in episodes[fold::3]:
            path=event.readings(trial)
            for time,(cue,(_,action,_)) in enumerate(zip(path,trial.trace,strict=True)):
                if cue not in passive or action not in commands or time+3>=len(path):
                    continue
                packet=[(lag,path[time+lag]) for lag in (1,2,3) if path[time+lag] not in passive]
                opportunities[cue,action]+=1
                received[cue,action]+=bool(packet)
                reported[cue,action].update(packet)
        folds.append((opportunities,received,reported))

    candidates, cues = [], {cue for cue,_ in folds[0][0]}
    for cue,action in product(sorted(cues), commands):
        pooled=Counter()
        stable=True
        for opportunities, received, reported in folds:
            positive=opportunities[cue,action]
            controls=sum(opportunities[cue,other] for other in commands if other!=action)
            reports=sum(received[cue,other] for other in commands if other!=action)
            if min(positive,controls)<12 or received[cue,action]/positive<.65 or reports/controls>.15:
                stable=False
                break
            for (delay,token), frequency in reported[cue,action].items():
                if frequency/positive >= minimum_effect/2:
                    pooled[delay,token]+=1
        kept=[(delay,token) for (delay,token),count in pooled.items() if count>=2]
        if stable and kept:
            lags,values=map(lambda options:tuple(sorted(set(options))),zip(*kept,strict=True))
            candidates.append(readout.Role(cue,action,lags,values))
    chosen, seen = [], set()
    for role in sorted(candidates,key=lambda item:(-len(item.tokens),item.cue,item.command)):
        if role.cue not in seen:
            chosen.append(role)
            seen.add(role.cue)
        if len(chosen)==2:
            break
    return tuple(chosen)


def run(identity):
    timing,method,law,draw=identity
    update=jitter if timing=='jitter' else ORIGINAL_UPDATE
    roles=pooled_roles if method=='window_union' else scoped.source_scoped_roles
    with (patch.object(tasks.LateSpecificationSampling,'observe',scoped.alias_report),
          patch.object(tasks.LateSpecificationSampling,'update',update),patch.object(compact,'shared_roles',roles)):
        result=compact.trial(('current',law,draw,True,'scoped'))
    return dict(result,timing=timing,method=method)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    cases=product(('fixed','jitter'),('per_symbol','window_union'),compact.LAWS,DRAWS)
    with ProcessPoolExecutor(max_workers=3) as pool:
        write_json(args.output,list(pool.map(run,cases)))
