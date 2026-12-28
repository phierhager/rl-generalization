"""Rebind archived programs from checked public reset and event readings."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from itertools import groupby, product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import variable_length_program_development as programs
from wide_transfer.envelope_learner import DeadlineController


CANDIDATE, REFERENCE = 'checked_event_codec', 'fresh_variable_programs'
CALIBRATION, ASSESS = (3, 6, 12), 32
FAMILIES = (programs.cutting_panel.tasks.CUTTING, programs.cutting_panel.tasks.CAPSTAN,
            programs.events_panel.tasks.BRACING)
slot = programs.slot


def canonical(path):
    return tuple(int(word) for word, _ in groupby(path))


def charts(old, new):
    if len(old) != len(new) or len(old) < 3:
        return ()
    scale = Fraction(new[1] - new[0], old[1] - old[0])
    intercept = new[0] - scale * old[0]
    return ((scale, intercept),) if all(scale * x + intercept == y for x, y in zip(old, new, strict=True)) else ()


def align(old_paths, new_paths, archive):
    support = defaultdict(set)
    for path in set(new_paths):
        for old in set(old_paths):
            for chart in charts(old, path):
                support[chart].add(path[0])
    proposals = set()
    retained = 0
    wanted = {path[0] for path in new_paths}
    for (scale, intercept), checked in support.items():
        if len(checked) < 3:
            continue
        targets = [(scale * root + intercept, tape) for root, tape in archive.items()]
        if any(key.denominator != 1 for key, _ in targets):
            continue
        transported = tuple(sorted((int(key), tape) for key, tape in targets))
        if not wanted <= {key for key, _ in transported}:
            continue
        retained += 1
        proposals.add(transported)
    if len(proposals) != 1:
        return {}, retained
    return dict(proposals.pop()), retained


def reference_paths(trials, reference, count):
    samples = trials.gather(DeadlineController(reference), count, 'codec_reference_histories')
    return tuple(canonical(slot.evidence.words_and_commands(trial)[0]) for trial, _ in samples)


def archive(design, family, law, seed):
    world = design.Episodes(family, law, 0, f'{seed}:discovery')
    try:
        with patch.object(world, 'discovery_scope', True):
            trials = slot.trials(world, programs.PASSIVE + programs.FIT)
            reference = design.reference(world)
            paths, commands = programs.reference_scope(trials, world, reference)
            passive = tuple(map(canonical, paths))
            counts = tuple(programs.complete_count(path) for path in paths)
            maximum = max(counts) if counts and min(counts) > 0 and len(commands) == 3 else 0
            bank, _ = programs.variable_programs(trials, reference, maximum, commands, seed) if maximum else ({}, 0)
            return bank, maximum, passive, world.spent
    finally:
        world.close()


def verify_gain(design, family, law, seed, bank, maximum):
    world = design.Episodes(family, law, 0, f'{seed}:assessment')
    try:
        with patch.object(world, 'discovery_scope', True):
            trials = slot.trials(world, ASSESS)
            reference = design.reference(world)
            actor = programs.VariableEvents(reference, maximum, None, bank)
            gathered = trials.gather(DeadlineController(actor), ASSESS, 'independent_rebound_codec_gain')
        width = design.ceiling(family, law) - world.baseline
        return mean((value - world.baseline) / width for _, value in gathered) if len(gathered) == ASSESS else 0.
    finally:
        world.close()


def compare(identity):
    family, law, draw = identity
    design = programs.PANELS[family]
    seed = f'disclosed-program-codec-alignment:{family}:{draw}'
    bank, maximum, old, _ = archive(design, family, 'stationary', f'{seed}:before')
    fresh, new_max, _, charge = archive(design, family, law, f'{seed}:fresh')
    reference = verify_gain(design, family, law, seed, fresh, new_max)
    key = dict(family=family, law=law, draw=draw)
    rows = [dict(key, arm=REFERENCE, chart_count=0, charge=charge, gain=reference, contexts=len(fresh))]
    world = design.Episodes(family, law, 0, f'{seed}:calibration')
    try:
        with patch.object(world, 'discovery_scope', True):
            trials = slot.trials(world, max(CALIBRATION))
            reference = design.reference(world)
            current = []
            for sample in range(1, max(CALIBRATION) + 1):
                current.extend(reference_paths(trials, reference, 1))
                if sample not in CALIBRATION:
                    continue
                rebound, candidates = align(old, current, bank)
                gain = verify_gain(design, family, law, seed, rebound, maximum)
                rows.append(dict(key, arm=CANDIDATE, calibration=sample, chart_count=candidates, contexts=len(rebound),
                                 charge=world.spent, gain=gain))
    finally:
        world.close()
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=12)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cases = product(FAMILIES, ('stationary', 'observation', 'actions'),
                    range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
