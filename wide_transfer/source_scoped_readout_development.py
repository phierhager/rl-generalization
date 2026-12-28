"""Test identification of two causes that yield the same public report symbols."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch
import argparse

from confirmatory.study import write_json
from wide_transfer import compact_readout_development as compact
from wide_transfer import observed_effect_external_tasks as tasks
from wide_transfer import acquired_readout_roles as readout
from wide_transfer import persistent_event_feedback as event

DRAWS=tuple(range(1969200,1969208))
ALIASED='shared_symbols'
SOURCE_SCOPED='source_scoped'
OBSERVE=tasks.LateSpecificationSampling.observe


def alias_report(task, regime, active):
    value=OBSERVE(task,regime,active)
    if value in (tasks.REPORT_B,tasks.REPORT_B+1):
        return value-tasks.REPORT_B+tasks.REPORT_A
    return value


def source_scoped_roles(episodes, passive, commands, minimum_effect):
    effects = []
    for fold in range(3):
        totals, outcomes, coverage = Counter(), Counter(), defaultdict(set)
        for trial_id, trial in enumerate(episodes[fold::3]):
            tokens = event.readings(trial)
            for index, (cue, (_, action, _)) in enumerate(zip(tokens, trial.trace, strict=True)):
                if cue not in passive or action not in commands:
                    continue
                for lag in range(1, min(3, len(tokens)-index-1)+1):
                    response = tokens[index+lag]
                    totals[cue,lag,action] += 1
                    if response not in passive:
                        key = (cue,lag,action,response)
                        outcomes[key] += 1
                        coverage[key].add(trial_id)
        effects.append((totals,outcomes,coverage))

    def supported(key):
        cue,lag,action,response = key
        for totals, outcomes, coverage in effects:
            active=totals[cue,lag,action]
            alternate=sum(totals[cue,lag,other] for other in commands if other!=action)
            elsewhere=sum(outcomes[cue,lag,other,response] for other in commands if other!=action)
            if min(active,alternate)<12 or len(coverage[key])<4:
                return False
            if outcomes[key]/active < minimum_effect or elsewhere/alternate > .06:
                return False
        return True

    candidates = defaultdict(list)
    for cue,lag,action,response in effects[0][1]:
        if supported((cue,lag,action,response)):
            candidates[cue,action].append((lag,response))
    roles, used = [], set()
    for (cue,action), values in sorted(candidates.items(),key=lambda item:(-len(item[1]),item[0])):
        lags, reports = map(lambda seq:tuple(sorted(set(seq))),zip(*values,strict=True))
        if cue not in used:
            roles.append(readout.Role(cue,action,lags,reports))
            used.add(cue)
        if len(roles)==2:
            break
    return tuple(roles)


def assay(identity):
    encoding, kind, law, draw=identity
    observe=alias_report if encoding==ALIASED else OBSERVE
    roles=source_scoped_roles if kind==SOURCE_SCOPED else compact.shared_roles
    with (patch.object(tasks.LateSpecificationSampling,'observe',observe),
          patch.object(compact,'shared_roles',roles)):
        row=compact.trial(('current',law,draw,True,'scoped'))
    return dict(row, symbol_encoding=encoding, discovery=kind)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    roster=product(('separate_symbols',ALIASED),('separate_token_rule',SOURCE_SCOPED),compact.LAWS,DRAWS)
    with ProcessPoolExecutor(max_workers=3) as pool:
        write_json(args.output,list(pool.map(assay,roster)))
