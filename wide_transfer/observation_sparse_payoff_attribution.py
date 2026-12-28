"""Reconstruct whether the signed discovery data could exercise retained parcel memory."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from csv import DictReader
from fractions import Fraction
from itertools import permutations, product
from math import comb
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer import observation_payoff_binding_development as study


design = study.composition.disclosed
SOURCE = 'observation-payoff-binding-development'


def exact_chance(correct, rounds, minimum):
    p = Fraction(correct, 3)
    return sum(comb(rounds, hits) * p**hits * (1-p)**(rounds-hits) for hits in range(minimum, rounds+1))


def sparse_payoff_chances(task):
    menu = task.actions
    # The three stationary grades require the three routing commands in this order.
    desired = tuple(task.expert(10+grade, None, 'stationary') for grade in range(3))
    designs = dict(coarse=((command,)*3 for command in menu),
                   independent_memory=product(menu, repeat=3),
                   coordinated_memory=permutations(menu, 3))
    result = {}
    for arm, assignments in designs.items():
        chances = [exact_chance(sum(a == b for a,b in zip(commands, desired, strict=True)), task.rounds, task.rounds-2)
                   for commands in assignments]
        fraction = sum(chances)/len(chances)
        result[arm] = dict(exact=str(fraction), positive_probability=float(fraction), assignments=len(chances))
    return result


def replay(request):
    family, law, draw, signed = request
    captured = []
    original = study.fitted.histories

    def histories(records):
        logged = original(records)
        captured.append(logged)
        return logged

    with patch.object(study.fitted, 'histories', histories):
        rows = study.evaluate((design.__name__, (family, law, draw)))
    for row, received in zip(rows, signed, strict=True):
        formatted = {key: '' if value is None else str(value) for key, value in row.items()}
        if any(formatted.get(key, '') != received[key] for key in received):
            raise ValueError('reproduce the complete protected candidate assessments before diagnosing their fitting evidence')
    _, training = captured
    panel = design.template
    spec = design.TASKS[family]
    teacher = panel.PublicPolicy(spec, law)
    floor = design.FAMILIES[family].baseline
    output = []
    for i,(words, actions, raw) in enumerate(training):
        state = teacher.start(words[0])
        routing, preferred, commanded, keys = 0, set(), set(), set()
        for age, action in enumerate(actions):
            best = teacher.action(state, len(actions)-age)
            if best != panel.KEEP:
                routing += action == best
                preferred.add(best)
                commanded.add(action)
                keys.add((words[age], words[age-1] if age else None))
            if age+1 < len(actions):
                state = teacher.advance(state, action, words[age+1])
        output.append(dict(family=family, law=law, draw=draw, reset=i, observed_reward=raw,
                           positive=raw>floor, correct_routes=routing, distinct_cued_actions=len(preferred),
                           distinct_logged_actions=len(commanded), distinct_logged_keys=len(keys)))
    return output


def signed_requests(source):
    dataset = source/f'{SOURCE}-arms.csv'
    if file_hash(dataset) != read_json(source/f'{SOURCE}-verification.json')['sha256']['arms.csv']:
        raise ValueError('require the original authenticated payoff binding cohort')
    family = design.catalogue()[0].PARCEL
    with dataset.open(encoding='utf-8', newline='') as stream:
        rows = [row for row in DictReader(stream) if row['family']==family and row['law'] in ('stationary','observation')]
    if len(rows) != 2*16*len(study.ARMS):
        raise ValueError('require all original protected discovery cohorts')
    return [(family, law, draw, [row for row in rows if row['law']==law and int(row['draw'])==draw])
            for law, draw in product(('stationary','observation'), range(2290700, 2290716))]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output/'resets.csv', [row for group in pool.map(replay, signed_requests(args.source)) for row in group])
    write_json(args.output/'exact.json', sparse_payoff_chances(design.TASKS[design.catalogue()[0].PARCEL]))
