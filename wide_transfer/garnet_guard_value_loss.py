"""Attribute the exact native guard gap to forced reference and supported steering."""

import argparse
from collections import defaultdict
from csv import DictReader
from math import exp, isclose
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import local_scope_observation_support as support
from wide_transfer import local_scope_replicated_reading_support as design
from wide_transfer import live_local_scope_transfer_external_native as garnet


GRADE = .992
LAST_CREDIT = garnet.TURNS - 2


def public_code(profile, turn, pos):
    return 1 + (profile * garnet.TURNS + turn) * garnet.STATES + pos


def plans(known, profile):
    transitions = support.garnet_transitions()
    values = garnet.optimal_values(profile, 'actions')
    future = dict.fromkeys(range(garnet.STATES), 0.)
    optimum, greedy = {}, {}
    for turn in range(LAST_CREDIT, -1, -1):
        current = {}
        for pos in range(garnet.STATES):
            when = turn, pos
            if when not in values:
                continue
            commands = [(0, 0.)]
            if public_code(profile, turn, pos) in known:
                choices = values[when]
                commands.extend((action, GRADE * exp(-3. * (max(choices) - value)))
                                for action, value in enumerate(choices))

            def return_(option):
                action, credit = option
                return credit + sum(probability * future[dest] for dest, probability in transitions[pos][action])

            selected = max(commands, key=return_)
            optimum[when] = selected
            greedy[when] = max(commands, key=lambda choice: choice[1])
            current[pos] = return_(selected)
        future = current
    return optimum, greedy


def occupancy(known, profile, plan):
    distributions = dict.fromkeys(range(garnet.STATES), 1. / (garnet.PROFILES * garnet.STATES))
    support_loss, steering_loss, returns = 0., 0., 0.
    transitions = support.garnet_transitions()
    for turn in range(LAST_CREDIT + 1):
        following = defaultdict(float)
        for pos, mass in distributions.items():
            action, credit = plan[turn, pos]
            returns += mass * credit
            if public_code(profile, turn, pos) in known:
                steering_loss += mass * (GRADE - credit)
            else:
                support_loss += mass * GRADE
            for destination, probability in transitions[pos][action]:
                following[destination] += mass * probability
        distributions = following
    return returns, support_loss, steering_loss


def attribute(known):
    optimal, forced, supported, witness = 0., 0., 0., 0.
    for profile in range(garnet.PROFILES):
        best, greedy = plans(known, profile)
        best_gain, reference, steering = occupancy(known, profile, best)
        ordinary, _, _ = occupancy(known, profile, greedy)
        optimal, forced, supported, witness = optimal + best_gain, forced + reference, supported + steering, witness + ordinary
    task = garnet.NativePopulationResponse
    scale = task.width / ((garnet.TURNS - 1) * (task.ceiling - task.baseline))
    return dict(exact_gain=optimal * scale, forced_reference_loss=forced * scale,
                supported_decision_loss=supported * scale, guarded_greedy_gain=witness * scale,
                steering_gain=(optimal - witness) * scale)


def read_native_rows(directory):
    verified = read_json(directory / 'verification.json')
    if verified['registration'] != design.support.seal() or verified['draws'] != len(design.DRAWS) * len(design.CASES):
        raise ValueError('require the verified recurrent support comparison')
    with (directory / 'signed-sources.csv').open(encoding='utf-8', newline='') as stream:
        receipts = list(DictReader(stream))
    samples = []
    for receipt in receipts:
        family, law = receipt['family'], receipt['law']
        if (family, law) == design.NATIVE:
            path = directory / 'source' / design.support.source_name(family, law, int(receipt['shard']))
            if file_hash(path) != receipt['source_sha256']:
                raise ValueError('native source must match its verified archive receipt')
            samples.extend(design.support.receipt(path))
    rows = design.support.ordered(samples)
    if [row['draw'] for row in rows] != list(design.DRAWS):
        raise ValueError('require all authenticated native policy vocabularies')
    return rows


def run(directory):
    for row in read_native_rows(directory):
        for name in ('fixed', 'replicated'):
            vocabulary = row[name]
            result = attribute(set(vocabulary['vocabulary']))
            total = result['exact_gain'] + result['forced_reference_loss'] + result['supported_decision_loss']
            if (not isclose(result['exact_gain'], vocabulary['exact_restricted_gain'], abs_tol=1.e-12)
                    or not isclose(total, vocabulary['exact_unrestricted_gain'], abs_tol=1.e-12)
                    or result['steering_gain'] < -1.e-12):
                raise ValueError('the occupancy decomposition must reproduce the independently sealed exact bounds')
            yield dict(draw=row['draw'], scope=name, vocabulary=len(vocabulary['vocabulary']), **result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verified-report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with design.registration():
        write_csv(args.output, list(run(args.verified_report)))
