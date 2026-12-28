"""Compare two prior numerical feedback hypotheses under disclosed replacement laws."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_json
from wide_transfer import interventional_motion_external_panel as previous
from wide_transfer import numeric_feedback_candidate as numeric
from wide_transfer import observed_effect_external_panel as latest
from wide_transfer import recurrent_pressure_admission_development as protected
from wide_transfer import sequential_readout_entry as entry
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


DRAWS = tuple(range(1969100,1969106))
LAWS = 'stationary','dynamics','objective','observation','actions'
FIT_LIMIT, SHORT, ASSAY = 18_000, 3, 64


def transposition(rules):
    (header, commands), = rules
    *prefix, slopes, rest, scale, target = header
    actions = header[5]
    weights = slopes[-len(commands):]
    ranked = sorted((commands.index(action) for action in actions), key=lambda index: (weights[index],index))
    low, high = ranked[0], ranked[-1]
    if weights[high]-weights[low] < 2.:
        return rules
    swapped=list(slopes)
    for group in range(2):
        l, r = 3+group*len(commands)+low, 3+group*len(commands)+high
        swapped[l], swapped[r] = swapped[r], swapped[l]
    return (((*prefix,tuple(swapped),rest,scale,target),commands),)


def screen(world,reference,capability,seed,reader,archive,score,floor):
    variants=tuple(dict.fromkeys((archive,transposition(archive))))
    policies=[numeric.restore(reference,rules,evidence=True) for rules in variants]
    ordinary=capability.catalogue.ordinary
    values=[[] for _ in policies]
    order=Random(f'paired-numeric-shortlist:{seed}')
    for _ in range(SHORT):
        choices=list(range(len(policies)))
        order.shuffle(choices)
        for index in choices:
            _, raw, _, verified=authenticated_reset(world,reader,policies[index],ordinary,floor,score)
            if raw < floor or not verified:
                return (),dict(rejected=True,outcomes=values)
            values[index].append(raw)
    winner=max(range(len(values)),key=lambda index:(mean(values[index]),-index))
    gain=mean(values[winner])-floor
    return (variants[winner] if gain>0 else ()),dict(rejected=False,outcomes=values,selected=winner)


def fit(panel,family,law,seed,arm,archive=(),*,assess=True):
    world=panel.Episodes(family,law,0,f'{seed}:fit')
    reference,cap,floor=panel.reference(world),world.pressure_capability(),world.baseline
    reader=CheckedTrials(EvidenceEpisodes(world,world.read_before_action))
    score=lambda _:world.raw
    try:
        if arm == 'cold':
            candidates,status,evidence=numeric.propose(world,reference,cap,FIT_LIMIT,seed,floor,score)
            rules=candidates[0][2] if candidates else ()
        else:
            rules,evidence=screen(world,reference,cap,seed,reader,archive,score,floor)
            status='complete'
        chosen_charge=world.spent
        audit={}
        if rules:
            with patch.object(protected,'control',lambda ref,_,key,*,evidence=False:numeric.restore(ref,key,evidence=evidence)):
                _,audit=entry.short_admission(world,reader,reference,cap,(0.,numeric.TAG,rules),floor,
                                             score,seed,reset=authenticated_reset)
            entry.verify_admission(audit,cap,floor,world.interface.horizon+1,seed)
        accepted=audit.get('status')=='approved'
        result=dict(charged=world.spent,fit_charge=chosen_charge,accepted=accepted,rule=rules if accepted else (),
                    status=status,audit=audit,evidence=evidence)
    finally:
        world.close()
    if assess:
        world=panel.Episodes(family,law,0,f'{seed}:independent')
        try:
            reference,cap=panel.reference(world),world.pressure_capability()
            actor=numeric.restore(reference,rules,evidence=True) if accepted else DeadlineController(reference)
            checked=CheckedTrials(EvidenceEpisodes(world,world.read_before_action))
            sampled=[authenticated_reset(world,checked,actor,cap.catalogue.ordinary,floor,score) for _ in range(ASSAY)]
            if not all(verified for _,_,_,verified in sampled):
                raise ValueError('numerical bank assessments must authenticate reset pressure')
            result.update(raw_gain=(mean(value for _,value,_,_ in sampled)-floor)/(panel.ceiling(family,law)-floor),
                          losses=sum(value<floor for _,value,_,_ in sampled))
        finally:
            world.close()
    return result


def case(identity):
    kind, law, draw = identity
    panel,family=(latest,latest.NUMERICAL_FAMILY) if kind=='shutter' else (previous,previous.WELD)
    seed=f'disclosed-fast-numeric-rebinding:{family}:{draw}'
    archive=fit(panel,family,'stationary',f'{seed}:archived','cold',assess=False)
    cold=fit(panel,family,law,seed,'cold')
    warm=fit(panel,family,law,seed,'bank',archive['rule']) if archive['accepted'] else None
    return dict(family=family,law=law,draw=draw,archive=archive,cold=cold,bank=warm)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    with ProcessPoolExecutor(max_workers=3) as pool:
        write_json(args.output,list(pool.map(case,product(('shutter','weld'),LAWS,DRAWS))))
