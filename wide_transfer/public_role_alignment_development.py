"""Test whether archived decision structure shortens repair under opaque recoding."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import evidence_selected_control as discovery
from wide_transfer import public_ordered_composition as composition
from wide_transfer import public_role_graph_external as linkage
from wide_transfer import public_role_probe_development as probes
from wide_transfer import public_spin_structure_engineering as engineering
from wide_transfer import readout_decision_selection as admission


SHORT_RESPONSES = 80
ARMS = 'full_cold', 'short_cold', 'short_archive'


class PermutedReadings(engineering.Relabel):
    def __init__(self, world, seed):
        self.original = world
        self.discovery_scope = world.discovery_scope
        self.labels = list(range(131072))
        Random(seed).shuffle(self.labels)

    def encode(self, reading):
        if type(reading) is not int or not 0 <= reading < len(self.labels):
            raise ValueError('the test permutation covers the registered public alphabets')
        return self.labels[reading]


def restricted_bank(archive, original):
    start, stop, slots, _, _, drives, finish = archive[0][0][2]

    def choose(model, current, evidence, supported, order, current_drives, commands, seed):
        if (model[:2] != (start, stop) or set(drives) != set(current_drives) or finish not in commands
                or tuple(time for time, _ in slots) != tuple(time for time, _ in current)):
            return []
        return original(model, current, evidence, supported, order, current_drives, (*current_drives, finish), seed)

    return choose


def fit(design, family, law, seed, *, short=False, archive=()):
    world = design.Episodes(family, law, 0, f'{seed}:fit')
    try:
        capability, reference = world.pressure_capability(), design.reference(world)
        trials = discovery.Trials(world, capability, engineering.MAX_FIT, world.baseline, lambda _: world.raw)
        shortlist = restricted_bank(archive, composition.build_bank) if archive else composition.build_bank
        responses = SHORT_RESPONSES if short else composition.RESPONSE
        with (patch.object(world, 'discovery_scope', True), patch.object(composition, 'RESPONSE', responses),
              patch.object(composition, 'build_bank', shortlist)):
            rules, evidence = probes.nominate(trials, reference, capability, seed, True, recover_single=True)
        fitting = world.spent
    finally:
        world.close()
    with patch.object(admission, 'restore', composition.restore), patch.object(admission.pressure, 'RESET_REPEATS', 16):
        certified = admission.admit_and_assess(design, family, law, seed, rules, fitting)
    return rules if certified['approved'] else (), dict(evidence, fitting=fitting, charged=certified['charged'],
                                                        offered=certified['offered'], losses=certified['losses'],
                                                        status=certified['audit']['status'])


def compare(identity):
    group, draw = identity
    design, family = ((engineering.spin, engineering.spin.NAME) if group == 'spin' else (linkage, linkage.tasks.LINKAGE))
    seed = f'disclosed-opaque-role-recoding:{family}:{draw}'
    archive, training = fit(design, family, 'stationary', f'{seed}:archive')
    native = design.Episodes

    def permuted(task, law, switch, key):
        return PermutedReadings(native(task, law, switch, key), f'{seed}:unseen-alphabet')

    results = []
    with patch.object(design, 'Episodes', permuted):
        for law, arm in product((*engineering.ORDINARY, *engineering.ADVERSE), ARMS):
            short = arm == 'short_cold' or arm == 'short_archive' and bool(archive)
            _, outcome = fit(design, family, law, f'{seed}:current:{law}', short=short,
                             archive=archive if arm == 'short_archive' else ())
            results.append(dict(family=family, law=law, draw=draw, arm=arm,
                                archive_available=bool(archive), archive_charge=training['charged'], **outcome))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    roster = product(('spin', 'linkage'), range(2086200, 2086208))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for cases in pool.map(compare, roster) for row in cases])
