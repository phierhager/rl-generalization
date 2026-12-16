"""Check whether repeated local differences preserve schedule context after recoding."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise, permutations, product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import passive_schedule_context_development as prior


LEVELS = 2, 4, 8, 16
TOP_GAPS, MIN_REPEATS, MIN_RETAINED, MIN_GAP_MASS = 24, 4, 6, .50
NAMESPACE = 'disclosed-repeated-gap-schedule-context'


def gap_candidates(paths):
    folds = []
    for part in (paths[::2], paths[1::2]):
        counts = Counter(abs(after-before) for path in part for before, after in pairwise(path) if after != before)
        ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        folds.append(({size for size, count in ranked[:TOP_GAPS] if count >= MIN_REPEATS}, counts))
    shared = folds[0][0] & folds[1][0]
    if len(shared) < MIN_RETAINED:
        return ()
    if any(sum(counts[gap] for gap in shared) < MIN_GAP_MASS * counts.total() for _, counts in folds):
        return ()
    return tuple(sorted({sign * gap for gap in shared for sign in (-1, 1)}))


class GapContext:
    def __init__(self, words, gaps):
        self.gaps = gaps
        self.components = {}
        unseen = set(words)
        while unseen:
            anchor = min(unseen)
            active = [anchor]
            unseen.remove(anchor)
            while active:
                word = active.pop()
                self.components[word] = anchor
                for offset in gaps:
                    adjacent = word + offset
                    if adjacent in unseen:
                        unseen.remove(adjacent)
                        active.append(adjacent)
        sizes = Counter(self.components.values())
        self.eligible = (bool(gaps) and sum(size > 1 for size in sizes.values()) >= 3
                         and len(sizes) <= .50*len(self.components)
                         and max(sizes.values(), default=0) <= .50*len(self.components))

    def __call__(self, word):
        if word in self.components:
            return self.components[word]
        neighbors = {self.components[word+offset] for offset in self.gaps if word+offset in self.components}
        return next(iter(neighbors)) if len(neighbors) == 1 else None


def fit_context(records, projection):
    program_returns, context_returns = {}, {}
    for program, word, value in records:
        context = projection(word)
        program_returns.setdefault(program, []).append(value)
        if context is not None:
            context_returns.setdefault((program, context), []).append(value)
    pooled = {program: mean(values) for program, values in program_returns.items()}
    conditional = {key: (sum(values) + prior.PRIOR_WEIGHT*pooled[key[0]])/(len(values) + prior.PRIOR_WEIGHT)
                   for key, values in context_returns.items()}
    return pooled, conditional


def validate_gap(folds, gaps):
    if not gaps:
        return False
    controls = tuple(prior.losses(folds, 1))
    for (train, valid), baseline in zip((folds, folds[::-1]), controls, strict=True):
        context = GapContext((word for _, word, _ in train), gaps)
        if not context.eligible:
            return False
        pooled, conditional = fit_context(train, context)
        error = mean((value - conditional.get((program, context(word)), pooled[program]))**2
                     for program, word, value in valid)
        if error >= prior.REQUIRED_ERROR_RATIO*baseline:
            return False
    return True


class GapProgram(prior.ProgramSelector):
    def __init__(self, incumbent, conditional, fallback, projection):
        super().__init__(incumbent, conditional, 1, fallback)
        self.projection = projection
        self.resolved = self.starts = 0

    def start(self, observation):
        word = observation[0] if isinstance(observation, tuple) else observation
        match = self.conditional.get(self.projection(word))
        self.starts += 1
        self.resolved += int(match is not None)
        return 0, self.choices if match is None else match


def actor(records, gaps, reference):
    context = GapContext((word for _, word, _ in records), gaps)
    pooled, conditional = fit_context(records, context)
    incumbent = max(pooled, key=lambda plan: (pooled[plan], plan))
    choices = {key: max(pooled, key=lambda plan: (conditional.get((plan, key), pooled[plan]), plan))
               for key in set(context.components.values())}
    return GapProgram(incumbent, choices, reference.fallback, context)


def assess(family, law, seed, records, gaps):
    world = prior.design.Episodes(family, law, 0, f'{seed}:assessment')
    try:
        trials = prior.trials_for(world, prior.ASSESS)
        policy = actor(records, gaps, prior.design.reference(world))
        with patch.object(world, 'discovery_scope', True):
            outcomes = trials.gather(prior.DeadlineController(policy), prior.ASSESS, 'independent_context_gap_assessment')
        gain_range = prior.design.ceiling(family, law) - world.baseline
        gain = mean((value-world.baseline)/gain_range for _, value in outcomes) if len(outcomes) == prior.ASSESS else None
        return gain, world.spent, not trials.clean, policy.resolved, len(set(policy.projection.components.values()))
    finally:
        world.close()


def matched_fits(family, law, seed, levels):
    design = prior.design
    world = design.Episodes(family, law, 0, seed)
    fits = [], []
    stages = []
    try:
        reference = design.reference(world)
        paths, passive = prior.neutral_histories(world, reference)
        period, alignment = prior.infer_period(paths)
        gaps = gap_candidates(paths)
        passive_charge = world.spent
        commands = tuple(command for command in world.pressure_capability().allowed_commands
                         if command != reference.fallback and command not in passive)
        if len(commands) != 3:
            raise ValueError('the disclosed schedule comparison requires three active commands')
        programs = tuple(first + second for first, second in product(permutations(commands), repeat=2))
        rng = Random(f'{seed}:program-assignment')
        trials = prior.trials_for(world, len(programs)*max(levels))
        with patch.object(world, 'discovery_scope', True):
            for repeat in range(1, max(levels)+1):
                order = list(programs)
                rng.shuffle(order)
                for program in order:
                    outcome = trials.sample(prior.clock_actor(program, reference), 'assigned_budgeted_program')
                    if outcome is None:
                        raise ValueError('each comparison requires the full shared protected schedule fit')
                    trial, value = outcome
                    fits[repeat % 2].append((program, trial.observation[0], value))
                if repeat in levels:
                    stages.append((repeat, world.spent-passive_charge, tuple(tuple(fold) for fold in fits)))
    finally:
        world.close()
    return programs, stages, passive_charge, (period, alignment, gaps)


def summary(identity):
    family, law, draw = identity
    seed = f'{NAMESPACE}:{family}:{draw}'
    programs, stages, passive_charge, (period, alignment, gaps) = matched_fits(family, law, seed, LEVELS)
    rows = []
    for repeat, charge, folds in stages:
        records = folds[0]+folds[1]
        modulo = prior.eligible_width(folds, [period])
        supported = validate_gap(folds, gaps)
        pooled = prior.assessment(family, law, seed, records, 1)
        stride = pooled if modulo == 1 else prior.assessment(family, law, seed, records, modulo)
        gap = assess(family, law, seed, records, gaps) if supported else (*pooled, 0, 0)
        rows.append(dict(family=family, law=law, draw=draw, repeats=repeat, schedule_resets=repeat*len(programs),
                         passive_charge=passive_charge, fit_charge=charge, alignment=alignment, modulus=period,
                         nominated_gaps=len(gaps)//2, gap_selected=supported, gap_components=gap[4],
                         gap_resolved=gap[3], modulo_selected=modulo > 1,
                         gain_pooled=pooled[0], gain_modulo=stride[0], gain_gap=gap[0],
                         equal_assessment_charge=pooled[1] == stride[1] == gap[1],
                         observed_loss=pooled[2] or stride[2] or gap[2]))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=8)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases = product((prior.STACK,), prior.LAWS, range(args.first_draw, args.first_draw+args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(summary, cases) for row in group])
