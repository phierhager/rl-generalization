"""Measure protected replay when public commitment counts vary across resets."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import commitment_slot_return_density as density
from wide_transfer import commitment_slot_transfer_external as events_panel
from wide_transfer import contextual_portfolio_transfer_external as cutting_panel
from wide_transfer import paired_event_program_development as paired
from wide_transfer.envelope_learner import DeadlineController


FIXED, ORDERED, VARIABLE = ARMS = 'fixed_decision_times', 'fixed_number_of_events', 'variable_number_of_events'
PANELS = {**dict.fromkeys(events_panel.NOMINATIONS, events_panel), **dict.fromkeys(cutting_panel.NOMINATIONS, cutting_panel)}
FAMILIES = (cutting_panel.tasks.CUTTING, cutting_panel.tasks.CAPSTAN, events_panel.tasks.BRACING, events_panel.tasks.CENSORED)
LAWS = 'stationary', 'dynamics', 'objective', 'observation', 'actions'
MAX_EVENTS, ASSESS = 16, 32
PASSIVE, FIT, slot = paired.PASSIVE, paired.FIT, paired.slot


def complete_count(words):
    pulses = slot.pulse_slots(words)
    changes = sum(previous != current for previous, current in zip(words, words[1:]))
    if 3 <= len(pulses) <= MAX_EVENTS and changes == 2 * len(pulses):
        return len(pulses)
    return 0


class VariableEvents(paired.Events):
    def action(self, state, remaining, abort=False):
        reference, _, pulse, ordinal, choices, clean = state
        if not abort and clean and choices is not None and pulse == 1 and ordinal <= len(choices):
            return choices[ordinal - 1]
        return self.reference.action(reference, remaining, abort)


def variable_programs(trials, reference, maximum, commands, seed, fit_count=FIT):
    rng = Random(f'{seed}:matched-complete-programs')
    receipts = []
    for _ in range(fit_count):
        tape = tuple(rng.choice(commands) for _ in range(maximum))
        result = trials.sample(DeadlineController(VariableEvents(reference, maximum, tape)), 'variable_event_randomized_program')
        if result is None:
            break
        trial, gain = result
        words, _ = slot.evidence.words_and_commands(trial)
        count = complete_count(words)
        acted = tuple(action for _, action, _ in trial.trace if action in commands)
        if 0 < count <= maximum and acted == tape[:count]:
            receipts.append((trial.observation[0], acted, gain - trials.floor))
    return slot.fit(receipts, commands, slot.REPLAY), len(receipts)


def reference_scope(trials, world, reference):
    outcomes = trials.gather(DeadlineController(reference), PASSIVE, 'variable_event_reference')
    if len(outcomes) != PASSIVE:
        return (), ()
    paths = tuple(slot.evidence.words_and_commands(trial)[0] for trial, _ in outcomes)
    neutral = {command for trial, _ in outcomes for _, command, _ in trial.trace}
    commands = tuple(sorted(set(world.pressure_capability().allowed_commands) - neutral - {reference.fallback}))
    return paths, commands


def routes(trials, world, reference, arm):
    paths, commands = reference_scope(trials, world, reference)
    if not paths:
        return (), 0, ()
    if arm == FIXED:
        schedule = slot.infer_opportunities(paths, required=PASSIVE)
        return schedule, len(schedule), commands
    if arm == ORDERED:
        return (), paired.event_count(paths), commands
    counts = tuple(complete_count(words) for words in paths)
    return (), max(counts) if min(counts) > 0 else 0, commands


def compare(identity):
    family, law, draw = identity
    design = PANELS[family]
    seed = f'disclosed-variable-length-programs:{family}:{draw}'
    results = []
    for arm in ARMS:
        world = design.Episodes(family, law, 0, f'{seed}:discovery')
        try:
            with patch.object(world, 'discovery_scope', True):
                trials = slot.trials(world, PASSIVE + FIT)
                reference = design.reference(world)
                schedule, maximum, commands = routes(trials, world, reference, arm)
                actor = VariableEvents if arm == VARIABLE else paired.Events
                programs, learned = {}, 0
                if maximum and len(commands) == 3:
                    if arm == VARIABLE:
                        programs, learned = variable_programs(trials, reference, maximum, commands, seed)
                    else:
                        def create(ref, tape):
                            return slot.Schedule(ref, schedule, tape) if arm == FIXED else actor(ref, maximum, tape)

                        programs, learned = paired.fit_programs(trials, reference, create, maximum, commands, seed)
            spent, discovery_failure = world.spent, not trials.clean
        finally:
            world.close()
        test = design.Episodes(family, law, 0, f'{seed}:assessment')
        try:
            with patch.object(test, 'discovery_scope', True):
                reference = design.reference(test)
                proposed = (slot.Schedule(reference, schedule, None, programs) if arm == FIXED else
                            actor(reference, maximum, None, programs))
                audit = slot.trials(test, ASSESS)
                outcomes = audit.gather(DeadlineController(proposed), ASSESS, 'variable_event_assessment')
            width = design.ceiling(family, law) - test.baseline
            gain = mean((payout - test.baseline) / width for _, payout in outcomes) if len(outcomes) == ASSESS else 0.
        finally:
            test.close()
        results.append(dict(family=family, law=law, draw=draw, arm=arm, maximum=maximum, contexts=len(programs),
                            complete=learned, charge=spent, gain=gain, scope_failure=discovery_failure or not audit.clean))
    return results


@cache
def suffix_scores(profile, position, stock, dynamics, objective):
    task = cutting_panel.tasks
    requests, _ = task.cut_contract(profile)
    if position == len(requests):
        return {0: 1}
    length = requests[position]
    proceeds = task.order_value(length, position, objective)
    options = Counter()
    for index in range(3):
        remnants = task.stock_cut(stock, index, length, dynamics)
        gain, later = (proceeds, remnants) if remnants is not None else (0, stock)
        for payoff, count in suffix_scores(profile, position + 1, later, dynamics, objective).items():
            options[gain + payoff] += count
    return dict(options)


def cutting_forecast():
    task = cutting_panel.tasks
    profiles = 12
    for law in LAWS:
        dynamics, objective = law == 'dynamics', law == 'objective'
        catalogs = []
        for profile in range(profiles):
            _, stock = task.cut_contract(profile)
            optimum, _ = task.optimum_cut(profile, 0, stock, dynamics, objective)
            catalogs.append(tuple(gain / optimum for gain, multiplicity in suffix_scores(profile, 0, stock, dynamics, objective).items()
                                  for _ in range(multiplicity)))
        for count in (24, 48, 96, 192):
            yield dict(law=law, fit_trials=count, expected=mean(density.curve(values, 1. / profiles, count) for values in catalogs),
                       probability_gain80=mean(1. - (1. - sum(value >= .80 for value in values) /
                                                     (profiles * len(values))) ** count for values in catalogs))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=8)
    cli.add_argument('--families', nargs='+', default=FAMILIES)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--forecast', type=Path, required=True)
    args = cli.parse_args()
    cases = product(args.families, LAWS, range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for rows in pool.map(compare, cases) for row in rows])
    write_csv(args.forecast, list(cutting_forecast()))
