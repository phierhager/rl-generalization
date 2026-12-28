"""Measure which released action directions were represented in the fitting trajectories."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from csv import DictReader
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import interventional_motion as motion
from wide_transfer import local_effect_composition as effects
from wide_transfer import observed_effect_external_panel as tasks
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials

N=8


def field(token, role):
    radix, power, lattice, origin, _, _, _ = role
    return ((token-origin)//lattice)//power % radix


def case(source):
    label, law, draw = source['family'], source['law'], int(source['draw'])
    previous=effects.case((label,law,draw))
    message=(json.dumps(previous,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()
    if sha256(message).hexdigest()!=source['sha256']:
        raise ValueError('the observational audit must follow the same verified fitting seed')
    seed=f"disclosed-checked-local-effect-rule:{tasks.STENCIL}:{draw}"
    paths=[]
    transitions=motion.transitions
    def observe(trial):
        path=transitions(trial)
        paths.append(path)
        return path

    with patch.object(motion,'transitions',observe):
        status,base,role,proof,charged=effects.collect(tasks,tasks.STENCIL,law,seed)
    if not base or not role:
        return dict(law=law,draw=draw,fit_status=status,role_available=False)
    (_,_,raw,fields,targets),commands=base[0]
    geometry=motion.Geometry(*raw)
    rules=(((effects.TAG,raw,fields,targets,role),commands),)
    measures={
        'literal': lambda token,act:(token,act),
        'heading': lambda token,act:(geometry.pose(token)[1],act),
        'local_operation': lambda token,act:(field(token,role),act)
    }
    supports={key:tuple({measure(token,act) for path in paths[fold::2] for token,act,_ in path} for fold in range(2))
              for key,measure in measures.items()}
    counts=Counter()
    world=tasks.Episodes(tasks.STENCIL,law,0,f'{seed}:additional-support-test')
    try:
        reader=CheckedTrials(EvidenceEpisodes(world,world.read_before_action))
        actor=effects.restore(tasks.reference(world),0,rules,evidence=True)
        mode=world.pressure_capability().catalogue.ordinary
        for _ in range(N):
            trial, raw, _, verified=authenticated_reset(world,reader,actor,mode,world.baseline,lambda _:world.raw)
            if not verified:
                raise ValueError('test traces require authenticated ordinary outcomes')
            for token,act,_ in transitions(trial):
                counts['actions']+=1
                if act==geometry.interact:
                    counts['local_operations']+=1
                for key,measure in measures.items():
                    covered=measure(token,act) in supports[key][0] and measure(token,act) in supports[key][1]
                    counts[f'{key}_supported']+=covered
                    if act==geometry.interact:
                        counts[f'{key}_supported_operations']+=covered
    finally:
        world.close()
    return dict(law=law,draw=draw,role_available=True,fit_sha256=proof['motion_path_sha256'],fit_charge=charged,**counts)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replays',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    with args.replays.open(newline='',encoding='utf-8') as source:
        rows=[item for item in DictReader(source) if item['family']=='current']
    with ProcessPoolExecutor(max_workers=3) as pool:
        write_csv(args.output,list(pool.map(case,rows)))
