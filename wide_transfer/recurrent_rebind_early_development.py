"""Check early repair clocks and paid interaction costs on disjoint disclosed draws."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.recurrent_rebind_development import NAMESPACE, PANELS, evaluate
from wide_transfer.recurrent_screen_evaluation import stages


DRAWS = range(1843300, 1843308)
OFFSETS = 4096, 8192, 16384


def checkpoints(result, evaluation, family, law, draw):
    switch = result['switch']
    reference = result['baseline']['value']
    width = result['ceiling']-reference
    seed = f'{NAMESPACE}:{family}:{draw}'
    values = {None: reference}
    for arm, record in result['arms'].items():
        receipt = record['receipt']
        for offset in OFFSETS:
            clock = switch+offset
            ticket = live_at(record['timeline'], clock)
            share = live_at(receipt['release_probability'], clock)
            if ticket not in values:
                values[ticket] = evaluation.assess_ticket(family, law, seed, ticket)['value']
            requests = [payout for start, finish, _end, operational, payout, _baseline in receipt['monitored']
                        if operational and switch <= start < finish <= clock]
            yield dict(family=family, law=law, draw=draw, arm=arm, offset=offset, switch=switch,
                       available=ticket is not None, point_gain=share*(values[ticket]-reference)/width,
                       released_requests=len(requests), raw_operational_losses=sum(value < reference for value in requests),
                       realized_gain_per_1000_interactions=1000*sum(value-reference for value in requests)/offset,
                       **stages(record, clock, switch))


def case(task):
    _, family, law, draw = task
    result, evaluation = evaluate(task)
    yield from checkpoints(result, evaluation, family, law, draw)


def outcomes(task):
    return list(case(task))


def report(output, workers):
    roster = [(index, family, law, draw) for index, panel in enumerate(PANELS)
              for family, spec in panel.FAMILIES.items() if spec.qualified
              for law, draw in product(panel.regimes(family), DRAWS)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for series in pool.map(outcomes, roster, chunksize=2) for row in series]
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=2)
    report(**vars(parser.parse_args()))
