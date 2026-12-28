"""Prospective engineering of live spatial policies with checked local effects."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_json
from wide_transfer import interventional_motion as motion
from wide_transfer import interventional_motion_monitor as watch
from wide_transfer import interventional_motion_rebinding as binding
from wide_transfer import interventional_motion_transfer as maps
from wide_transfer import local_effect_composition as effect
from wide_transfer import observed_effect_external_panel as design
from wide_transfer import recurrent_context_transfer_evaluation as context
from wide_transfer import recurrent_context_transfer_study as report
from wide_transfer import recurrent_screen_evaluation as screening
from wide_transfer.history_repair_study import tuples


ARMS='local_effect_cold','reidentify_local_effect','audit_retained_effect'
MAIN=ARMS[-1]
PHASES=(*report.PHASES, context.EARLY_CLOCK)
PANEL=context.Evaluation('disclosed-live-local-effects', design.FAMILIES, design.regimes, design.Episodes,
                         design.reference, design.witness, design.floor, design.raw_return, design.ceiling,
                         nominations=design.NOMINATIONS)
DRAWS=(1966520,1966521)
LAWS='stationary','actions','dynamics','objective','observation'
BINDING=binding.rebind
TAG='checked_local_effect_scope'


def encode(rules, readings):
    return (*rules, ((TAG, readings), ())) if readings else rules


def control(reference, horizon, rules, *, evidence=False):
    if len(rules)==1:
        return motion.restore(reference,rules,evidence=evidence)
    ((tag,_mode,raw,fields,targets),commands), ((extension,roles),values) = tuples(rules)
    if tag!=motion.TAG or extension!=TAG or values:
        raise ValueError('an added operation needs the same checked geometry')
    translated=(((effect.TAG,raw,fields,targets,roles),commands),)
    return effect.restore(reference,horizon,translated,evidence=evidence)


def fitted(world, reference, capability, deadline, seed, floor, score, *, applied):
    roles=()

    def supported(left,right,shape):
        nonlocal roles
        if applied:
            roles=effect.roles(left,right,shape)
        return maps.normalized_fields(left,right,shape)

    with patch.object(motion,'fit_fields',supported):
        options,status,proof=motion.propose(world,reference,capability,deadline,seed,floor,score,mode='map')
    return tuple((weight,mode,encode(rules,roles)) for weight,mode,rules in options),status,dict(proof,local_effect=roles)


def rebind(world,reference,capability,deadline,seed,floor,score,archived,*,reset,reidentify):
    trials=[]
    def record(*args):
        trial,raw,used,verified=reset(*args)
        if verified and raw>=floor:
            trials.append(motion.transitions(trial))
        return trial,raw,used,verified

    rules,status,charged=BINDING(world,reference,capability,deadline,seed,floor,score,archived,reset=record)
    if rules is None or len(archived)==1:
        return rules,status,charged
    if not reidentify:
        return encode(rules, archived[1][0][1]), status, charged
    shape=motion.Geometry(*rules[0][0][2])
    folds=tuple(tuple(step for path in trials[fold::2] for step in path) for fold in range(2))
    roles=effect.roles(*folds,shape)
    return encode(rules,roles) if roles else None,status,charged


def run(world,reference,seed,floor,score,arm,*,build,**kwargs):
    def observe(*args):
        return fitted(*args,applied=True)
    from functools import partial
    with patch.object(binding,'rebind',partial(rebind, reidentify=arm!='audit_retained_effect')):
        return watch.run(world,reference,seed,floor,score,arm,structural=True,reuse=(arm!='local_effect_cold'),
                         build=observe,**kwargs)


def case(identity):
    with (patch.multiple(context,ARMS=ARMS,BUILDERS=dict.fromkeys(ARMS),control=control),
          patch.object(screening,'run',run)):
        row=PANEL.case(*identity)
    with patch.object(report,'ARMS',ARMS), patch.object(report.shared,'verify',watch.verify):
        report.validate(PANEL,row,identity)
    baseline=row['baseline']['value']
    results={}
    for arm,record in row['arms'].items():
        audits=record['receipt']['attempts']
        results[arm]=dict(
            gains={phase:(item['offered_value']-baseline)/(row['ceiling']-baseline)
                   for phase,item in record['scores'].items()},
            alarms=record['alarms'], any_raw_loss=bool(record['raw_losses']),
            releases=[(item['start'],item['finish'],len(item['rules']),item['fitted'].get('warm_rebind',False))
                      for item in audits if item['approved']])
    return dict(identity=identity,switch=row['switch'],early_clock=row['early_clock'],results=results)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    combinations=product((design.STENCIL,),LAWS,DRAWS)
    with ProcessPoolExecutor(max_workers=3) as pool:
        write_json(args.output,list(pool.map(case,combinations)))
