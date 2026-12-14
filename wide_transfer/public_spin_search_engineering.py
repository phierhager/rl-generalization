"""Compare evidence ordering with a shuffle of the same spin policy bank."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import evidence_selected_control as discovery
from wide_transfer import public_cue_spin_external as design
from wide_transfer import public_frame_partition as frame
from wide_transfer import public_ordered_composition as method
from wide_transfer import public_spin_structure_engineering as source
from wide_transfer import readout_decision_selection as admission


DRAWS = range(2085900, 2085916)
LAWS, ARMS = source.ORDINARY, ('ranked', 'shuffled')


def check(law, seed, options, spent):
    world = design.Episodes(design.NAME, law, 0, f'{seed}:search')
    try:
        cap = world.pressure_capability()
        trials = discovery.Trials(world, cap, source.MAX_FIT - spent, world.baseline, lambda _: world.raw)
        with patch.object(world, 'discovery_scope', True):
            chosen, tested, promising = method.select(trials, design.reference(world), options)
        charged, resets = world.spent, len(trials.receipts)
    finally:
        world.close()
    with patch.object(admission, 'restore', method.restore), patch.object(admission.pressure, 'RESET_REPEATS', 16):
        result = admission.admit_and_assess(design, design.NAME, law, seed, chosen, spent + charged)
    return dict(tested=tested, promising=promising, charge=charged, resets=resets, approved=result['approved'],
                gain=result['offered'], losses=result['losses'])


def compare(identity):
    law, draw = identity
    initial, _, paid = source.spin_logs(law, draw, method.SOURCE, True)
    model = frame.fit(tuple(path for path, _ in initial))
    bank, evidence = [], {}
    if model:
        responses, commands, spent = source.spin_logs(law, draw, method.RESPONSE, False)
        bank, evidence = method.nominate(initial, responses, commands, 0, f'matched-spin-rank:{draw}', model=model)
        paid += spent
    shuffled = bank[:]
    Random(f'shuffle-identical-spin-bank:{draw}').shuffle(shuffled)
    seed = f'disclosed-matched-spin-rank:{draw}'
    results = {arm: check(law, seed, options, paid) for arm, options in zip(ARMS, (bank, shuffled), strict=True)}
    return dict(law=law, draw=draw, bank=len(bank), supported=evidence.get('supported'), results=results)


def summarize(records):
    if [(row['law'], row['draw']) for row in records] != list(product(LAWS, DRAWS)):
        raise ValueError('include all paired search decisions in the declared order')
    for law in (*LAWS, 'all'):
        rows = [record for record in records if law == 'all' or record['law'] == law]
        common = [record['results'] for record in rows if all(trial['approved'] for trial in record['results'].values())]
        result = dict(law=law, draws=len(rows), common_approved=len(common),
                      common_saving_resets=mean(r['shuffled']['resets'] - r['ranked']['resets'] for r in common) if common else None)
        for arm in ARMS:
            values = [row['results'][arm] for row in rows]
            result.update({f'{arm}_approved': sum(value['approved'] for value in values),
                           f'{arm}_mean_resets': mean(value['resets'] for value in values),
                           f'{arm}_offered': mean(value['gain'] for value in values)})
        yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--records', type=Path)
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    if args.records:
        with args.records.open(encoding='utf-8') as stream:
            records = [json.loads(line) for line in stream]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as workers:
            records = list(workers.map(compare, product(LAWS, DRAWS)))
    write_csv(args.output, list(summarize(records)))


if __name__ == '__main__':
    main()
