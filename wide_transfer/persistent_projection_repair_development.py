"""Reuse a recurrent public projection to shorten fitting after a change."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import balanced_return_probe_development as probes
from wide_transfer import checked_pressure_memory_service as service


maps = probes.return_maps
PREVIOUS, RECHECK = 10, 6
WIDTHS = 2, 3, 4
MIN_PERSISTENCE, MAX_DRIFT = .4, .15


def persistence(readings, width):
    residues = readings % width
    counts = Counter(int(word) for word in residues.ravel())
    mass = [count / residues.size for count in counts.values()]
    if len(mass) != width or min(mass) < .10:
        return -1.
    chance = sum(share ** 2 for share in mass)
    repeat = float(np.equal(residues[:, 1:], residues[:, :-1]).mean())
    return (repeat-chance)/(1.-chance)


def qualify(archive, recent):
    evidence = [(min(persistence(archive[::2], width), persistence(archive[1::2], width)), width) for width in WIDTHS]
    value, width = max(evidence)
    repeat = min(persistence(recent[::2], width), persistence(recent[1::2], width))
    return (width if value >= MIN_PERSISTENCE and abs(repeat-value) <= MAX_DRIFT else None), value, repeat


def histories(design, family, law, seed, count):
    world = design.Episodes(family, law, 0, seed)
    try:
        cap = world.pressure_capability()
        limit = count * (world.interface.horizon+1)
        trials = maps.evidence.Trials(world, cap, limit, world.baseline, lambda _:world.raw)
        with patch.object(world, 'discovery_scope', True):
            readings = service.cadence.evidence.gather(trials, design.reference(world), count, 'public_projection_survey')
        if readings is None or not trials.clean:
            raise ValueError('each passive evidence fold requires a complete protected history')
        return readings[0], world.spent
    finally:
        world.close()


def assignment(commands, width, seed):
    rng = Random(seed)
    contexts, values = list(range(4)), list(commands)
    rng.shuffle(contexts)
    rng.shuffle(values)
    tables = [tuple(values[probes.multiply(rate, contexts[i]) ^ offset] for i in range(width))
              for rate, offset in product(range(4), repeat=2)]
    rng.shuffle(tables)
    return tables


def fit_map(design, family, law, seed, width):
    world = design.Episodes(family, law, 0, f'{seed}:target-fitting')
    try:
        cap, reference = world.pressure_capability(), design.reference(world)
        commands = tuple(command for command in cap.allowed_commands if command != reference.fallback)
        count = 2*len(commands)+probes.RESETS
        limit = count * (world.interface.horizon+1)
        trials = maps.evidence.Trials(world, cap, limit, world.baseline, lambda _:world.raw)
        with patch.object(world, 'discovery_scope', True):
            returns = [maps.response(trials, reference, (command,), 2, 'short_constant_screen') for command in commands]
            if any(value is None for value in returns):
                raise ValueError('need a complete protected constant screen')
            best = commands[max(range(len(commands)), key=returns.__getitem__)]
            if width is None:
                return (best,), (best,), world.spent
            tables = assignment(commands, width, f'{seed}:return-probes')
            sample = [trials.sample(maps.actor(table, reference), 'short_projection_fit') for table in tables]
            if any(record is None for record in sample):
                raise ValueError('need all protected assignments on the retained projection')
        words = [maps.evidence.words_and_commands(trial, include_terminal=True) for trial, _ in sample]
        design_rows = np.asarray([maps.features(path, commands, width) for path in words])
        target = np.asarray([raw-world.baseline for _, raw in sample])
        _, spread, _, weights = maps.fit(design_rows, target)
        chosen = tuple(commands[i] for i in (weights/spread).reshape(width, -1).argmax(axis=1))
        return chosen, (best,), world.spent
    finally:
        world.close()


def compare(identity):
    family, law, draw = identity
    design = probes.disclosed.panel(family)
    seed = f'disclosed-public-projection-repair:{family}:{draw}'
    archive, before = histories(design, family, 'stationary', f'{seed}:earlier', PREVIOUS)
    recent, after = histories(design, family, law, f'{seed}:now', RECHECK)
    kept, earlier_strength, recent_strength = qualify(archive, recent)
    arms = {'reused_projected_history': kept, 'fixed_three_contexts': 3, 'screened_constant': None}
    rows = []
    for arm, width in arms.items():
        table, base, fit_charge = fit_map(design, family, law, seed, width)
        gain = probes.assessed(design, family, law, seed, table)
        incumbent = probes.assessed(design, family, law, seed, base)
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, width=width, archived_persistence=earlier_strength,
                         checked_persistence=recent_strength, gain=gain, constant_gain=incumbent, lift=gain-incumbent,
                         archived_charge=before, renewal_survey_charge=after, fitting_charge=fit_charge))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=8)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases = product(probes.FAMILIES, maps.ORDINARY, range(args.first_draw,args.first_draw+args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
