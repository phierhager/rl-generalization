"""Compare public role recovery under sparse, previously unseen readings."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import public_frame_partition as exact
from wide_transfer import public_partial_roles as partial
from wide_transfer import public_spin_structure_engineering as engineering


SPIN = engineering.spin.NAME
SPIN_TASK = engineering.spin.TASKS[SPIN]
CONTROLS = engineering.other.tasks.QUOTA, engineering.other.tasks.TELEGRAPH, engineering.other.tasks.VANE
LAWS = 'stationary', 'dynamics', 'observation', 'actions'
PERTURBATION = .02


def replace_readings(paths, seed, offset):
    rng = Random(seed)
    altered, original = [], []
    count = 0
    for path in paths:
        output = list(path)
        flags = [False] * len(path)
        for time in range(SPIN_TASK.prefix, SPIN_TASK.commit):
            if rng.random() < PERTURBATION:
                count += 1
                output[time] = offset + count
                flags[time] = True
        altered.append(tuple(output))
        original.append(tuple(flags))
    return tuple(altered), tuple(original), count


def assess_spin(model, paths, changed, law):
    if not model:
        return dict(correct=False, covered_original=0., resolved_new=0, repeats=0)
    start, stop, period, roles = model
    actual = engineering.actual_sites(model, law)
    matches = ((start, stop, period) == (SPIN_TASK.prefix, SPIN_TASK.commit, SPIN_TASK.sites)
               and all(len(group) == 1 for group in actual) and len(set(map(frozenset, actual))) == SPIN_TASK.sites)
    index = {word: role for role, members in enumerate(roles) for word in members}
    covered_original = original = resolved_new = repeats = 0
    for path, flags in zip(paths, changed, strict=True):
        for at in range(SPIN_TASK.prefix, SPIN_TASK.commit, SPIN_TASK.sites):
            resolved = []
            for word, replace in zip(path[at:at + SPIN_TASK.sites], flags[at:at + SPIN_TASK.sites], strict=True):
                role = index.get(word)
                if role is not None:
                    resolved.append(role)
                if replace:
                    resolved_new += role is not None
                else:
                    original += 1
                    covered_original += role is not None
            repeats += len(resolved) != len(set(resolved))
    return dict(correct=matches, covered_original=covered_original / original,
                resolved_new=resolved_new, repeats=repeats)


def compare(identity):
    family, law, draw = identity
    design = engineering.spin if family == SPIN else engineering.other
    seed = f'disclosed-rare-public-readings:{family}:{law}:{draw}'
    histories, _, charged = engineering.logs(design, family, law, seed, 24, nonrepeating=True)
    paths = tuple(path for path, _ in histories)
    conditions = [('native', paths, None, None, 0)]
    if family == SPIN:
        validation, _, _ = engineering.logs(design, family, law, f'{seed}:validation', 12, nonrepeating=True)
        validation = tuple(path for path, _ in validation)
        conditions = [('native', paths, validation, tuple((False,) * len(path) for path in validation), 0)]
        sparse, _, altered = replace_readings(paths, f'{seed}:source', 1_000_000)
        unseen, flags, _ = replace_readings(validation, f'{seed}:validation', 2_000_000)
        conditions.append(('rare', sparse, unseen, flags, altered))
    rows = []
    for condition, sources, validation, flags, altered in conditions:
        for arm, learn in (('exact', exact.fit), ('partial', partial.fit)):
            model = learn(sources)
            metrics = assess_spin(model, validation, flags, law) if family == SPIN else {}
            rows.append(dict(family=family, law=law, draw=draw, condition=condition, arm=arm, fitted=bool(model),
                             charged=charged, altered=altered, **metrics))
    return rows


class RareReadings(engineering.Relabel):
    """Preserve physical histories while introducing independent rare words."""

    def __init__(self, world, seed):
        self.original = world
        self.discovery_scope = world.discovery_scope
        self.mask_rng = Random(seed)
        self.frame_mask = set()
        self.episode, self.clock = 0, 0

    def encode(self, reading):
        if self.clock in self.frame_mask:
            return 1_000_000 + self.episode * SPIN_TASK.horizon + self.clock
        return reading

    def reset(self):
        self.episode += 1
        self.clock = 0
        self.frame_mask = {time for time in range(SPIN_TASK.prefix, SPIN_TASK.commit)
                           if self.mask_rng.random() < PERTURBATION}
        return self.encode(self.original.reset())

    def step(self, action):
        command, outcome = self.original.step(action)
        self.clock += 1
        return command, outcome._replace(observation=self.encode(outcome.observation))


def payout(identity):
    law, draw = identity
    build = engineering.spin.Episodes

    def masked(family, regime, switch, seed):
        return RareReadings(build(family, regime, switch, seed), f'{seed}:rare-readings')

    with patch.object(engineering.spin, 'Episodes', masked):
        frozen = engineering.controller(law, draw)
        with patch.object(exact, 'fit', partial.fit), patch.object(engineering.compose, 'nominate', partial.nominate):
            adapted = engineering.controller(law, draw)
    return [dict(law=law, draw=draw, arm=arm, charged=result['charged'], gain=result['gain'],
                 approval=result['approval'], losses=result['losses'], graph=result['study']['graph'],
                 queries=result['tested'], positive=result['screen_positive'])
            for arm, result in (('exact', frozen), ('partial', adapted))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--payout', action='store_true')
    settings = parser.parse_args()
    if settings.payout:
        roster = product((*engineering.ORDINARY, *engineering.ADVERSE), range(2078300, 2078308))
        run = payout
    else:
        roster = (*product((SPIN,), LAWS, range(2078200, 2078212)), *product(CONTROLS, LAWS, range(2078212, 2078214)))
        run = compare
    with ProcessPoolExecutor(max_workers=settings.workers) as pool:
        write_csv(settings.output, [row for result in pool.map(run, roster, chunksize=2) for row in result])


if __name__ == '__main__':
    main()
