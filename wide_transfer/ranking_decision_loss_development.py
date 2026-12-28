"""Attribute protected ranking assessment errors after source roles were learned."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

from confirmatory.study import read_json, write_csv
from wide_transfer import compact_readout_development as compact
from wide_transfer import composable_effect_external_panel as design
from wide_transfer import composable_effect_external_tasks as tasks
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials

ASSESS=32


def case(row):
    family, law, draw = row['family'],row['law'],row['draw']
    seed=f'disclosed-ranking-loss-diagnosis:{draw}'
    world=design.Episodes(family,law,0,seed)
    reference,cap=design.reference(world),world.pressure_capability()
    policy=compact.control(reference,world.interface.horizon,row['rules'],evidence=True)
    keys={role.cue:index for index,role in enumerate(policy.base.roles)}
    checked=CheckedTrials(EvidenceEpisodes(world,world.read_before_action))
    mode=cap.catalogue.ordinary
    outcomes=Counter()
    action=policy.base.action

    def observe(state,remaining,abort=False):
        command=action(state,remaining,abort=abort)
        (_, cue, _, _), data, _, _=state
        if cue not in (tasks.HIGH,tasks.LOW) or abort:
            return command
        correct=world.task.levels[1]>world.task.levels[0] if cue==tasks.HIGH else world.task.levels[1]<world.task.levels[0]
        actual=DRIVE[int(correct)^int(law=='objective')^int(law=='actions')]
        packet=[]
        for source_cue in (tasks.SOURCE_A,tasks.SOURCE_B):
            history=data[keys[source_cue]]
            decoded=[entry.token-tasks.PACKET for entry in history]
            if law=='observation':
                decoded=[2-value for value in decoded]
            packet.append(round(median(decoded)) if decoded else None)
        both=all(value is not None for value in packet)
        correct_readings=both and tuple(packet)==tuple(world.task.levels)
        outcomes['requests']+=1
        outcomes['both_available']+=both
        outcomes['both_correct']+=correct_readings
        outcomes['decision_correct']+=command==actual
        outcomes['decision_error_given_correct_reports']+=correct_readings and command!=actual
        outcomes['other_decision_errors']+=not correct_readings and command!=actual
        return command

    policy.base.action=observe
    try:
        for _ in range(ASSESS):
            _,raw,_,valid=authenticated_reset(world,checked,policy,mode,world.baseline,lambda _:world.raw)
            if not valid:
                raise ValueError('these assessment receipts need the assigned pressure')
            outcomes['losses']+=raw<world.baseline
        return dict(law=law,draw=draw,**outcomes)
    finally:
        world.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    cohort=[row for row in read_json(args.source) if row['method']=='pooled_window']
    assert len(cohort)==60
    with ProcessPoolExecutor(max_workers=3) as pool:
        write_csv(args.output,list(pool.map(case,cohort)))
