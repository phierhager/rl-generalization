"""Project the value of protected receipt features before reading external outcomes."""

import argparse
from collections import defaultdict
from itertools import product
from math import prod
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import commitment_slot_return_density as replay
from wide_transfer import completed_window_transfer_external_tasks as tasks


SOURCES = tuple(tasks.COMMANDS.index(command) for command in sorted(tasks.COMMANDS))
LAWS = 'stationary', 'dynamics', 'objective'
DROPOUT, BACKACTION = .002, .006


def phase_paths(law):
    edited, alternate = law == 'dynamics', law == 'objective'
    for initial, slip in product(range(3), product(range(2), repeat=len(SOURCES))):
        phase, reports = initial, []
        probability = prod(BACKACTION if event else 1 - BACKACTION for event in slip) / 3
        for source, change in zip(SOURCES, slip, strict=True):
            phase = (phase + source * (1 + edited) + change) % 3
            reports.append((phase + edited + source) % 3)
        yield (phase - alternate) % 3, tuple(reports), probability


def bridge_paths(law):
    edited, alternate = law == 'dynamics', law == 'objective'
    for strain in range(3):
        yield (strain + alternate) % 3, tuple((strain + (1 + edited) * source) % 3 for source in SOURCES), 1 / 3


def readings(reports):
    for missing in product(range(2), repeat=len(reports)):
        probability = prod(DROPOUT if hidden else 1 - DROPOUT for hidden in missing)
        symbols = tuple(0 if hidden or report == 2 else report + 1 for hidden, report in zip(missing, reports, strict=True))
        yield symbols, probability


def projections(factory, law, representation, source):
    groups = defaultdict(lambda: [0.] * 3)
    for target, states, state_mass in factory(law):
        for reports, report_mass in readings(states):
            if representation == 'all_receipt_symbols':
                key = tuple(bool(outcome) for outcome in reports)
            elif representation == 'single_receipt_symbol':
                key = bool(reports[source])
            else:
                key = reports[source]
            groups[key][target] += state_mass * report_mass
    return tuple(groups.values())


def phase_gain(projection):
    probability = sum(max(row) for row in projection)
    rounds = tasks.PhaseInspection.rounds
    charge = sum(source + 1 for source in SOURCES) * rounds
    return (.82 * probability + .18 * probability ** rounds) * (1 - .0015 * charge)


def bridge_gain(projection):
    best = 0.
    for assigned in product(range(3), repeat=len(projection)):
        mass = [0., 0., 0.]
        for action, labels in zip(assigned, projection, strict=True):
            for target, probability in enumerate(labels):
                mass[(action - target) % 3] += probability
        exact, within, wrong = mass
        conductivity = exact + .71 * within + .55 * wrong
        values = [.72 * conductivity ** links + .28 * (.55 + .16 * (exact + within) ** links + .29 * exact ** links)
                  for links in (4, 5)]
        best = max(best, sum(values) / 2)
    return best


def forecast():
    for name, law in product((tasks.NATIVE, tasks.STEERING), LAWS):
        for row in replay.describe(name, tasks.TASKS[name], law):
            if row['fit_trials'] == 48:
                yield dict(row, fresh_program_gain_at_full_operation=.95 * row['expected_gain'])

    models = ((tasks.INSPECTION, phase_paths, phase_gain), (tasks.TRIMMING, bridge_paths, bridge_gain))
    formats = 'single_receipt_symbol', 'single_completed_window', 'all_receipt_symbols'
    for (name, factory, gain), law, representation in product(models, LAWS, formats):
        measured = ((gain(projections(factory, law, representation, source)), source)
                    for source in (range(len(SOURCES)) if representation != 'all_receipt_symbols' else (-1,)))
        value, source = max(measured)
        yield dict(family=name, law=law, representation=representation, best_source_slot=source,
                   ideal_decision_gain=value, ideal_at_full_operation=.95 * value)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    write_csv(cli.parse_args().output, list(forecast()))
