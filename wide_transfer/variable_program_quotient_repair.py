"""Test whether public event counts identify archived program assignments after recoding."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import variable_program_codec_repair as prior


REFERENCE, AFFINE, QUOTIENT = 'fresh_complete_programs', 'whole_affine_path', 'event_count_quotient'
CALIBRATION = 4, 8, 12


def contexts(paths):
    observed = defaultdict(set)
    for path in paths:
        changes = len(path) - 1
        if changes % 2:
            return {}
        observed[path[0]].add(changes // 2)
    return {key: next(iter(counts)) for key, counts in observed.items()} if all(len(row) == 1 for row in observed.values()) else {}


def agrees(mapping, discovered):
    return all(root in mapping and len(mapping[root]) == count for root, count in discovered.items())


def lattices(archive, discovered):
    if len(discovered) < 3:
        return ()
    possible = set()
    if agrees(archive, discovered):
        possible.add(tuple(sorted(archive.items())))
    first, last = min(discovered), max(discovered)
    gap = last - first
    tapes = tuple(tape for _, tape in sorted(archive.items()))
    for span in range(len(discovered) - 1, len(tapes)):
        step, remainder = divmod(gap, span)
        if remainder or step == 0 or any((key - first) % step for key in discovered):
            continue
        for prior_steps in range(len(tapes) - span):
            begin = first - prior_steps * step
            for order in (tapes, tapes[::-1]):
                projected = tuple((begin + index * step, tape) for index, tape in enumerate(order))
                if agrees(dict(projected), discovered):
                    possible.add(projected)
    return tuple(sorted(possible))


def projected_programs(archive, public_paths):
    discovered = contexts(public_paths)
    options = lattices(archive, discovered)
    if not options:
        return {}, 0
    variants = tuple(dict(option) for option in options)
    keys = set.intersection(*(set(option) for option in variants))
    decided = [(key, {option[key] for option in variants}) for key in keys]
    return {key: programs.pop() for key, programs in decided if len(programs) == 1}, len(options)


def compare(identity, laws):
    family, draw = identity
    design = prior.programs.PANELS[family]
    seed = f'disclosed-program-decision-quotient:{family}:{draw}'
    archived, maximum, old, _ = prior.archive(design, family, 'stationary', f'{seed}:archive')
    rows = []
    for law in laws:
        key = dict(family=family, draw=draw, law=law)
        fresh, new_max, _, spent = prior.archive(design, family, law, f'{seed}:fresh')
        gain = prior.verify_gain(design, family, law, seed, fresh, new_max)
        rows.append(dict(key, arm=REFERENCE, charge=spent, gain=gain, contexts=len(fresh)))
        world = design.Episodes(family, law, 0, f'{seed}:calibration')
        try:
            with patch.object(world, 'discovery_scope', True):
                trials = prior.slot.trials(world, max(CALIBRATION))
                reference = design.reference(world)
                public = []
                for count in range(1, max(CALIBRATION) + 1):
                    public.extend(prior.reference_paths(trials, reference, 1))
                    if count not in CALIBRATION:
                        continue
                    for arm, (rules, candidates) in ((AFFINE, prior.align(old, public, archived)),
                                                     (QUOTIENT, projected_programs(archived, public))):
                        gain = prior.verify_gain(design, family, law, seed, rules, maximum)
                        rows.append(dict(key, arm=arm, calibration=count, charge=world.spent, gain=gain,
                                         contexts=len(rules), compatible=candidates))
        finally:
            world.close()
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=16)
    cli.add_argument('--families', nargs='+', default=prior.FAMILIES)
    cli.add_argument('--laws', nargs='+', default=('stationary', 'observation', 'actions'))
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cases = product(args.families, range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        method = partial(compare, laws=args.laws)
        write_csv(args.output, [row for group in pool.map(method, cases) for row in group])
