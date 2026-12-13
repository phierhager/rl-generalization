"""Separate available targets from ranking among them in disclosed numerical repair."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

from confirmatory.study import read_json, write_json
from wide_transfer import interventional_motion_external_panel as tasks
from wide_transfer import numeric_feedback_candidate as numeric
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials

TRIALS = 32


def assessed(law, draw, fold, rules):
    world = tasks.Episodes(tasks.WELD, law, 0, f'numerical-transport-bank:{draw}:{fold}')
    try:
        reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        cap, floor = world.pressure_capability(), world.baseline
        policy = numeric.restore(tasks.reference(world), rules, evidence=True)
        outcomes = [authenticated_reset(world, reader, policy, cap.catalogue.ordinary, floor, lambda _: world.raw)
                    for _ in range(TRIALS)]
        if not all(verified for _, _, _, verified in outcomes):
            raise ValueError('bank diagnostics need matched protected pressure')
        width = tasks.ceiling(tasks.WELD, law)-floor
        return (mean(raw for _, raw, _, _ in outcomes)-floor)/width
    finally:
        world.close()


def compare(row):
    law, draw = row['law'], row['draw']
    warm = row['transported']
    evidence = warm['evidence']
    if 'template' not in evidence:
        return dict(law=law, draw=draw, bank=False, admitted=warm['approved'])
    (header, commands), = evidence['template']
    variants = [(((*header[:-1], target), commands),) for _, target in evidence['targets']]
    first = [assessed(law, draw, 0, rules) for rules in variants]
    best = max(range(len(first)), key=first.__getitem__)
    champion = assessed(law, draw, 1, variants[best])
    warm_assessed = assessed(law, draw, 1, evidence['template'])
    return dict(law=law, draw=draw, bank=True, admitted=warm['approved'], targets=evidence['targets'],
                first=first, best=evidence['targets'][best][1], chosen=evidence['chosen'],
                champion=champion, warm_assessed=warm_assessed, gain=warm_assessed if warm['approved'] else 0.)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=3) as pool:
        write_json(args.output, list(pool.map(compare, read_json(args.source))))
