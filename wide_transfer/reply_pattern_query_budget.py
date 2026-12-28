"""Price passive and balanced commitment assignments for joint reply policies."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import chain, product
from pathlib import Path
from random import Random
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import reply_pattern_development as model
from wide_transfer.envelope_learner import DeadlineController


NAMESPACE = 'disclosed-reply-pattern-query-budget'
PREFIXES = 8, 16, 24, 32, 48
ARMS = 'independent', 'balanced_by_reply'


class BalancedReader(model.PatternReader):
    def __init__(self, reference, frame, commands, labels, assignment, pending, random):
        super().__init__(reference, frame, commands, labels, assignments=assignment)
        self.pending, self.random, self.chosen = pending, random, {}

    def action(self, state, remaining, abort=False):
        bits = self.context_bits(state)
        if abort or bits is None:
            return super().action(state, remaining, abort)
        if remaining not in self.chosen:
            pool = self.pending.setdefault(bits, [])
            if not pool:
                pool.extend(self.random.sample(self.commands, len(self.commands)))
            self.chosen[remaining] = pool.pop()
        return self.chosen[remaining]


def fit_prefixes(design, family, law, seed, frame, commands, labels, mode):
    world, reference, trials = model.exclusive.scoped_trials(design, family, law, f'{seed}:fit-return', PREFIXES[-1])
    try:
        uniform = Random(f'{seed}:commitment-index')
        balanced = tuple(Random(f'{seed}:stratified:{fold}') for fold in range(2))
        pending, folds = ({}, {}), ([], [])
        prefixes = {}
        with patch.object(world, 'discovery_scope', True):
            for repeat in range(PREFIXES[-1]):
                fold = repeat % 2
                assigned = tuple(uniform.choice(commands) for _ in range(trials.span))
                if mode == 'independent':
                    actor = model.PatternReader(reference, frame, commands, labels, assignments=assigned)
                else:
                    actor = BalancedReader(reference, frame, commands, labels, assigned, pending[fold], balanced[fold])
                outcome = trials.sample(DeadlineController(actor), 'protected_random_reply_commitment')
                if outcome is None:
                    break
                trial, raw = outcome
                folds[fold].extend(model.observations(actor, trial, raw - world.baseline))
                if repeat + 1 in PREFIXES:
                    layout = model.fit_layout(chain.from_iterable(folds), model.FULL, ())
                    policies = tuple(model.fit_layout(fold, model.FULL, ())[2] for fold in folds)
                    agreement = bool(policies[0]) and policies[0] == policies[1] == layout[2]
                    prefixes[repeat + 1] = layout, agreement, world.spent
        return prefixes
    finally:
        world.close()


def compare(identity):
    family, law, draw = identity
    design = model.PANELS[family]
    seed = f'{NAMESPACE}:{family}:{draw}'
    frame, commands, _, labels, discovery_charge = model.discover(design, family, law, seed)
    results, cache = [], {}
    for mode in ARMS:
        prefixes = fit_prefixes(design, family, law, seed, frame, commands, labels, mode) if labels else {}
        for number in PREFIXES:
            layout, agreement, fitting = prefixes.get(number, ((model.FULL, (), {}), False, 0))
            key = tuple(sorted(layout[2].items()))
            if key and key not in cache:
                screen, charged = model.assess(design, family, law, seed, frame, commands, labels, layout,
                                               model.SCREEN, screen=True)
                admitted = screen >= .10
                gain, _ = model.assess(design, family, law, seed, frame, commands, labels, layout,
                                       model.ASSESS) if admitted else (0., 0)
                cache[key] = admitted, gain, charged
            admitted, gain, charged = cache.get(key, (False, 0., 0))
            results.append(dict(family=family, law=law, draw=draw, arm=mode, fit_resets=number, contexts=len(layout[2]),
                                folds_agree=agreement, checked_alphabet=bool(labels), accepted=admitted, gain=gain,
                                discovery_charge=discovery_charge, fit_charge=fitting, screen_charge=charged))
    return results


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=8)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cases = product(model.PANELS, model.exclusive.LAWS, range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
