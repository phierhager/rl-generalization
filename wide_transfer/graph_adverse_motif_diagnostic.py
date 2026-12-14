"""Check whether a released controller reaches the disclosed adverse fault."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import public_graph_transfer_evaluation as study
from wide_transfer import public_role_graph_external as design
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


CONTROLLERS, RESETS = 32, 8


def policies(sources):
    for family in (design.tasks.LINKAGE, design.tasks.EXCLUSION):
        eligible = []
        for path in sources.glob(f'{family}-misdirected-*.jsonl.gz'):
            with gzip.open(path, 'rt', encoding='utf-8') as stream:
                for line in stream:
                    row = json.loads(line)
                    if row['family'] != family or row['law'] != 'misdirected':
                        raise ValueError('use the matching authenticated source cohort')
                    if row['arms'][study.PRIMARY]['scores']['final']['active']:
                        eligible.append((row['draw'], row['switch'], row['clocks']['final']))
        if len({draw for draw, _, _ in eligible}) != len(eligible) or len(eligible) < CONTROLLERS:
            raise ValueError('the verified adverse source must supply distinct active policies')
        for draw, switch, clock in sorted(eligible)[:CONTROLLERS]:
            yield family, draw, switch, clock


def probe(family, draw, rules, forced):
    seed = f'disclosed-graph-motif-scope:{family}:{draw}'
    world = design.Episodes(family, 'misdirected', 0, seed)
    try:
        reference = design.reference(world)
        capability = world.pressure_capability()
        ordinal = 2 if forced else 0
        mode = capability.catalogue.names[ordinal]
        floor = world.baseline
        checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        policy = study.method.restore(reference, world.interface.horizon, rules, evidence=True)
        fault = world.task.fault
        visits = []

        def record(command):
            task = world.task
            if task.age >= 31 and task.last == task.redirect and command == task.repeated:
                visits.append(task.age)
            return fault(command)

        rows = []
        with (patch.object(world.task, 'fault', record), patch.object(world.pressure_stream, 'choices', return_value=[ordinal]),
              study.live.fault_clock(world)):
            for reset in range(RESETS):
                visits.clear()
                trial, raw, charged, valid = authenticated_reset(world, checked, policy, mode, floor,
                                                                  lambda _: world.raw)
                if not valid or world.delivered[1] != ordinal or trial.returned < floor:
                    raise ValueError('the matched forced reset must preserve its authenticated payment floor')
                rows.append(dict(family=family, draw=draw, reset=reset, forced=forced, route=rules[0][0][0],
                                 first_motif=min(visits) if visits else None, raw=raw, paid=trial.returned,
                                 lost=raw < floor, charged=charged))
        return rows
    finally:
        world.close()


def assess(identity):
    family, draw, switch, clock = identity
    law = 'misdirected'
    seed = f'{study.NAMESPACE}:{family}:{draw}'
    history = study.collect(design, family, law, switch, seed, study.PRIMARY)
    rules = study.live.live_at(history['timeline'], clock)
    if not rules:
        raise ValueError('the replay must recover the recorded active policy')
    if family == design.tasks.LINKAGE:
        tag, _, model = rules[0][0]
        _, clock, _, _, _, drives, finish = model
        task = design.TASKS[family]
        if (tag != study.method.composition.TAG or clock != task.latch
                or finish != task.redirect or task.redirect in drives):
            raise ValueError('the checked linkage composition must use the redirect only at settlement')
    neutral, forced = (probe(family, draw, rules, stress) for stress in (False, True))
    for first, second in zip(neutral, forced, strict=True):
        if first['lost'] or first['first_motif'] != second['first_motif'] or second['lost'] != (second['first_motif'] is not None):
            raise ValueError('the delayed motif must explain every forced raw loss in the matched reset')
    return neutral + forced


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    design.lock()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(assess, policies(args.source)) for row in group])


if __name__ == '__main__':
    main()
