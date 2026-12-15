"""Test whether passive observation compression can guide protected program selection."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise, permutations, product
from math import gcd
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import evidence_selected_control as protected
from wide_transfer import return_map_transfer_external as design
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.return_occupancy_development import WIDTHS
from wide_transfer.return_probe_budget_learner import ClockTable, clock_actor


LAWS = 'stationary', 'dynamics', 'objective', 'observation', 'actions'
PASSIVE, FIT_PER_PROGRAM, ASSESS = 12, 16, 64
REPEATED_DIFFERENCES, MIN_REPETITIONS, MIN_ALIGNMENT = 6, 4, .85
PRIOR_WEIGHT, REQUIRED_ERROR_RATIO = 2, .98
STACK = design.tasks.STACK
NAMESPACE = 'disclosed-passive-schedule-context'


def repeated_period(paths):
    differences = [abs(after-before) for path in paths for before, after in pairwise(path) if after != before]
    ranked = sorted(Counter(differences).items(), key=lambda item: (-item[1], item[0]))
    recurring = [size for size, count in ranked[:REPEATED_DIFFERENCES] if count >= MIN_REPETITIONS]
    if len(recurring) != REPEATED_DIFFERENCES:
        return None, 0.
    period = gcd(*recurring)
    return period, mean(delta % period == 0 for delta in differences)


def infer_period(paths):
    if any(type(word) is not int for path in paths for word in path):
        return None, 0.
    folds = paths[::2], paths[1::2]
    (left, first), (right, second) = map(repeated_period, folds)
    alignment = min(first, second)
    if left is None or left != right or left <= 1 or alignment < MIN_ALIGNMENT:
        return None, alignment
    for fold in folds:
        raw = {word for path in fold for word in path}
        compressed = {word % left for word in raw}
        initial = {path[0] % left for path in fold}
        if len(raw) < .4 * sum(map(len, fold)) or len(compressed) > .3 * len(raw) or len(initial) < 3:
            return None, alignment
    return left, alignment


def trials_for(world, count):
    deadline = world.spent + count * (world.interface.horizon + 1)
    return protected.Trials(world, world.pressure_capability(), deadline, world.baseline, lambda _: world.raw)


def neutral_histories(world, reference):
    trials = trials_for(world, PASSIVE)
    records = trials.gather(DeadlineController(reference), PASSIVE, 'reference_observation_history')
    if len(records) != PASSIVE or not trials.clean:
        raise ValueError('the passive comparison requires full checked reference histories')
    paths, commands = zip(*(protected.words_and_commands(trial) for trial, _ in records), strict=True)
    return paths, {command for path in commands for command in path}


def width_summary(identity):
    family, law, draw = identity
    world = design.Episodes(family, law, 0, f'{NAMESPACE}:passive:{family}:{draw}')
    try:
        paths, _ = neutral_histories(world, design.reference(world))
        width, alignment = infer_period(paths)
        return dict(family=family, law=law, draw=draw, inferred_period=width,
                    fold_alignment=alignment, charged=world.spent)
    finally:
        world.close()


def fit(records, width):
    pooled, local = defaultdict(list), defaultdict(list)
    for program, word, value in records:
        pooled[program].append(value)
        local[program, word % width].append(value)
    pooled = {program: mean(values) for program, values in pooled.items()}
    return pooled, {key: (sum(values) + PRIOR_WEIGHT*pooled[key[0]])/(len(values) + PRIOR_WEIGHT)
                    for key, values in local.items()}


def losses(folds, width):
    for train, valid in (folds, folds[::-1]):
        pooled, local = fit(train, width)
        yield mean((value-local.get((program, word % width), pooled[program]))**2 for program, word, value in valid)


def eligible_width(folds, candidates):
    baseline = tuple(losses(folds, 1))
    evaluated = [(tuple(losses(folds, width)), width) for width in candidates if width and width > 1]
    verified = [(mean(scores), width) for scores, width in evaluated
                if all(score < REQUIRED_ERROR_RATIO*control for score, control in zip(scores, baseline, strict=True))]
    return min(verified)[1] if verified else 1


class ProgramSelector(ClockTable):
    def __init__(self, global_program, conditional, width, fallback):
        super().__init__(global_program, fallback)
        self.conditional, self.width = conditional, width

    def start(self, observation):
        word = observation[0] if isinstance(observation, tuple) else observation
        return 0, self.conditional.get(word % self.width, self.choices)

    def advance(self, state, _command, _observation):
        age, program = state
        return age+1, program

    def action(self, state, _remaining, abort=False):
        age, program = state
        return self.fallback if abort else program[age % len(program)]


def build_selector(records, width, reference):
    pooled, local = fit(records, width)
    incumbent = max(pooled, key=lambda program: (pooled[program], program))
    conditional = {context: max(pooled, key=lambda program: (local.get((program, context), pooled[program]), program))
                   for context in {context for _, context in local}} if width > 1 else {}
    return DeadlineController(ProgramSelector(incumbent, conditional, width, reference.fallback))


def assessment(family, law, seed, records, width):
    world = design.Episodes(family, law, 0, f'{seed}:assessment')
    try:
        trials = trials_for(world, ASSESS)
        policy = build_selector(records, width, design.reference(world))
        with patch.object(world, 'discovery_scope', True):
            outcomes = trials.gather(policy, ASSESS, 'independently_assessed_program_selector')
        loss = not trials.clean
        scale = design.ceiling(family, law)-world.baseline
        gain = mean((value-world.baseline)/scale for _, value in outcomes) if len(outcomes) == ASSESS else None
        return gain, world.spent, loss
    finally:
        world.close()


def schedule_summary(identity):
    family, law, draw = identity
    seed = f'{NAMESPACE}:schedule:{family}:{draw}'
    world = design.Episodes(family, law, 0, seed)
    try:
        reference = design.reference(world)
        paths, passive = neutral_histories(world, reference)
        period, alignment = infer_period(paths)
        passive_charge = world.spent
        capability = world.pressure_capability()
        commands = tuple(command for command in capability.allowed_commands
                         if command != reference.fallback and command not in passive)
        halves = tuple(permutations(commands))
        programs = tuple(first + second for first, second in product(halves, repeat=2))
        if len(commands) != 3:
            raise ValueError('the disclosed schedule diagnostic requires three active commands')
        rng = Random(f'{seed}:schedule-assignment')
        fits = [], []
        trials = trials_for(world, len(programs)*FIT_PER_PROGRAM)
        with patch.object(world, 'discovery_scope', True):
            for repeat in range(FIT_PER_PROGRAM):
                order = list(programs)
                rng.shuffle(order)
                for program in order:
                    result = trials.sample(clock_actor(program, reference), 'assigned_program_fit')
                    if result is None:
                        raise ValueError('each protected comparison needs the same complete program fit')
                    trial, value = result
                    fits[repeat % 2].append((program, trial.observation[0], value))
        charge = world.spent
    finally:
        world.close()
    widths = dict(pooled=1, previous_widths=eligible_width(fits, WIDTHS),
                  learned_period=eligible_width(fits, [period]))
    scores, rows = {}, []
    for arm, width in widths.items():
        if width not in scores:
            scores[width] = assessment(family, law, seed, fits[0]+fits[1], width)
        gain, assessment_charge, loss = scores[width]
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, selected_width=width, inferred_period=period,
                         fold_alignment=alignment, empirical_gain=gain, assessment_loss=loss,
                         passive_charge=passive_charge, fit_charge=charge-passive_charge, assessment_charge=assessment_charge))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('passive', 'schedules'))
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=8)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    draws = range(args.first_draw, args.first_draw+args.draws)
    with ProcessPoolExecutor(max_workers=4) as pool:
        if args.mode == 'passive':
            cases = product(design.NOMINATIONS, (*LAWS, 'aliased', 'misdirected'), draws)
            write_csv(args.output, list(pool.map(width_summary, cases)))
        else:
            cases = product((STACK,), LAWS, draws)
            write_csv(args.output, [row for group in pool.map(schedule_summary, cases) for row in group])
