"""Compare complete programs only where their reset decisions differ."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations, product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import checked_program_return_screen as live
from wide_transfer import return_probe_structure_external as recent


direction, gaps, prior = live.direction, live.gaps, live.prior
earlier = prior.design
MELODY = next(family for family, law in recent.NOMINATIONS.items() if law == 'actions')
FOCUS = next(family for family, law in recent.NOMINATIONS.items() if law == 'dynamics')
PANELS = {earlier.tasks.STACK: earlier, earlier.tasks.CONVERTER: earlier, MELODY: recent, FOCUS: recent}
NAMESPACE = 'disclosed-selection-at-program-disagreement'
ALL, FILTER, RETREAT = 'all_returns', 'disagreement_only', 'retreat_on_agreement'
ARMS = ALL, FILTER, RETREAT
RESET_CAP = 128


class CompareAtReset(prior.ClockTable):
    def __init__(self, policies, branch, retreat):
        super().__init__(policies[branch].choices, policies[branch].fallback)
        self.policies, self.branch, self.retreat = policies, branch, retreat
        self.disagrees = False

    def start(self, observation):
        tapes = tuple(policy.start(observation)[1] for policy in self.policies)
        self.disagrees = tapes[0] != tapes[1]
        return 0, tapes[self.branch]

    def advance(self, state, _command, _observation):
        age, program = state
        return age+1, program

    def action(self, state, _remaining, abort=False):
        age, tape = state
        return self.fallback if abort or (self.retreat and not self.disagrees) else tape[age % len(tape)]


def pair_order(rng):
    while True:
        start = rng.randrange(2)
        yield start
        yield 1-start


def screen(design, family, law, seed, rules, mode):
    world = design.Episodes(family, law, 0, f'{seed}:screen')
    try:
        reference = design.reference(world)
        span = world.interface.horizon+1
        policies = tuple(live.restore(reference, span-1, rule).base for rule in rules)
        trials = prior.trials_for(world, 2*live.SCREEN)
        order = pair_order(Random(f'{seed}:screen-order'))
        branch = next(order)
        changes, scores = 0, ([], [])
        with patch.object(world, 'discovery_scope', True):
            for _ in range(RESET_CAP):
                if not trials.available():
                    break
                actor = CompareAtReset(policies, branch, mode == RETREAT)
                outcome = trials.sample(prior.DeadlineController(actor), 'program_disagreement_screen')
                if outcome is None:
                    break
                changes += int(actor.disagrees)
                if mode == ALL or actor.disagrees:
                    scores[branch].append(outcome[1])
                    branch = next(order)
        ready = trials.clean and all(len(arm) >= 2 for arm in scores)
        selection = int(not ready or mean(scores[1]) >= mean(scores[0]))
        return selection, dict(charged=world.spent, resets=len(trials.receipts), informative=changes,
                               screened_candidate=len(scores[1]), screened_control=len(scores[0]),
                               usable_screen=ready, observed_screen_loss=not trials.clean)
    finally:
        world.close()


def assessment(design, family, law, seed, rules):
    world = design.Episodes(family, law, 0, f'{seed}:assessment')
    try:
        policy = live.restore(design.reference(world), world.interface.horizon, rules)
        trials = prior.trials_for(world, prior.ASSESS)
        with patch.object(world, 'discovery_scope', True):
            outcomes = trials.gather(policy, prior.ASSESS, 'independent_program_disagreement_assessment')
        if len(outcomes) != prior.ASSESS:
            raise ValueError('each assessed selection requires the full independent reset cohort')
        gain = mean((value-world.baseline)/(design.ceiling(family, law)-world.baseline) for _, value in outcomes)
        return gain
    finally:
        world.close()


def fit(design, family, law, seed):
    world = design.Episodes(family, law, 0, seed)
    try:
        reference = design.reference(world)
        paths, passive = prior.neutral_histories(world, reference)
        offsets = gaps.gap_candidates(paths)
        commands = sorted(set(world.pressure_capability().allowed_commands) - passive - {reference.fallback})
        if len(commands) != 3:
            raise ValueError('the disclosed comparison requires three observed non-reference commands')
        halves = tuple(permutations(commands))
        programs = tuple(first+last for first, last in product(halves, repeat=2))
        with patch.object(world, 'discovery_scope', True):
            data = live.fit_programs(prior.trials_for(world, len(programs)*live.REPEATS), reference, programs, seed)
        if data is None:
            raise ValueError('the matched comparison requires a complete protected fit')
        basis = direction.features(programs)
        records = data[0]+data[1]
        mode, _ = direction.structural_check(data, basis, offsets, gaps.validate_gap(data, offsets))
        if mode == 'unresolved':
            mode = None
        pooled, _ = gaps.fit_context(records, lambda _: None)
        incumbent = max(pooled, key=lambda tape: (pooled[tape], tape))
        control = gaps.GapProgram(incumbent, {}, reference.fallback, gaps.GapContext((), ()))
        candidate = control if mode is None else direction.predictor_policy(reference, records, basis, offsets, mode)
        return (live.rules_for(control), live.rules_for(candidate)), mode
    finally:
        world.close()


def compare(identity):
    family, law, draw = identity
    design = PANELS[family]
    seed = f'{NAMESPACE}:{family}:{draw}'
    rules, mode = fit(design, family, law, seed)
    oracle = tuple(assessment(design, family, law, seed, rule) for rule in rules)
    rows = []
    for arm in ARMS:
        selection, evidence = screen(design, family, law, seed, rules, arm)
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, structure_mode=mode, selection=selection,
                         assessed_gain=oracle[selection], model_rank_gain=oracle[1], pooled_gain=oracle[0],
                         assessed_selection_gap=max(oracle)-oracle[selection], **evidence))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=16)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases = product(PANELS, prior.LAWS, range(args.first_draw, args.first_draw+args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
