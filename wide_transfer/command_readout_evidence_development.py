"""Check whether packed public readings retain randomized command history."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
from random import Random

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import live_action_memory_external, live_additive_recipe_external, live_frame_memory_external, live_report_group_external
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.first_disagreement_comparison import protected
from wide_transfer.history_return_contrast_development import feedback, unwrap
from wide_transfer.live_action_memory_external_tasks import TRAP
from wide_transfer.live_additive_recipe_external_tasks import CONVEYOR
from wide_transfer.live_frame_memory_external_tasks import FERMENTER
from wide_transfer.live_report_group_external_tasks import PASSAGE
from wide_transfer.panel import REGIMES
from wide_transfer.recipe_probe_excitation_development import reads


FAMILIES = {CONVEYOR: live_additive_recipe_external, TRAP: live_action_memory_external,
            FERMENTER: live_frame_memory_external, PASSAGE: live_report_group_external}
DRAWS = range(2300988, 2300999)
LAGS = 1, 2, 3
FITTING = 8
SEARCH_RESIDUE = 8192
ANCHORS = 8
PHYSICAL_FIELDS = {CONVEYOR: {1: (4, 121), 2: (4, 484)}, TRAP: {1: (4, 6561)}, FERMENTER: {1: (3, 1)}}


class Hold:
    guards, table = {}, {}

    def __init__(self, command, fallback):
        self.command, self.fallback, self.representation = command, fallback, self

    def start(self, _observation):
        return None

    def advance(self, _state, _command, _observation):
        return None

    def action(self, _state, _remaining, abort=False):
        return self.fallback if abort else self.command


class Prefix(Hold):
    def __init__(self, commands, fallback):
        super().__init__(fallback, fallback)
        self.program = commands

    def start(self, _observation):
        return 0

    def advance(self, state, _command, _observation):
        return state + 1

    def action(self, state, _remaining, abort=False):
        return self.program[state] if not abort and state < len(self.program) else self.fallback


def tape(paths, commands):
    indexed = {command: index for index, command in enumerate(commands)}
    lookback = max(LAGS)
    observations, earlier = [], []
    for path in paths:
        values, actions = zip(*path, strict=True)
        if any(type(value) is not int or value < 0 for value in values):
            return None
        for time in range(lookback, len(path)):
            observations.append(values[time])
            earlier.append(tuple(indexed[actions[time - lag]] for lag in LAGS))
    return np.asarray(observations, dtype=np.int64), np.asarray(earlier, dtype=np.int64)


def fields(fit, assigned, command_count, *, search_residue=SEARCH_RESIDUE):
    """Find digits whose observed values are determined by an earlier command."""
    per_command = [np.flatnonzero(assigned == command) for command in range(command_count)]
    if min(map(len, per_command)) < ANCHORS:
        return
    index = np.asarray([positions[:ANCHORS] for positions in per_command])
    anchored = fit[index]
    range_end = min(search_residue, int(np.max(fit))) + 1
    for width in range(2, command_count + 1):
        for start in range(1, range_end, 512):
            residue = np.arange(start, min(start + 512, range_end))
            sampled = (anchored[None, :, :] // residue[:, None, None]) % width
            representative = sampled[:, :, 0]
            matches = np.all(sampled == representative[:, :, None], axis=(1, 2))
            distinct = representative.max(axis=1) != representative.min(axis=1)
            for divider, mapping in zip(residue[matches & distinct], representative[matches & distinct], strict=True):
                if np.all(fit // divider % width == mapping[assigned]):
                    yield width, int(divider), tuple(map(int, mapping))


def check(policy, observations, assigned):
    width, divider, lookup = policy
    return float(np.mean(observations // divider % width == np.asarray(lookup)[assigned]))


def matched_observations(panel, family, law, seed, commands, lag):
    """Compare protected twin histories that vary a single assigned pulse."""
    random = Random(f'{seed}:prefixes:{lag}')
    pairs, spend = [], 0
    for index, (left, right) in enumerate(combinations(commands, 2)):
        pivot = random.randrange(5, 26)
        prefix = tuple(random.choice(commands) for _ in range(pivot))
        after = tuple(random.choice(commands) for _ in range(lag - 1))

        def enroll(trials, _capability, pulse):
            actor = Prefix((*prefix, pulse, *after), trials.world.interface.fallback)
            record = trials.sample(DeadlineController(actor), 'matched_single_pulse')
            if record is None:
                raise ValueError('paired interventions require two authenticated protected receipts')
            trial, _ = record
            words, _commands = feedback.evidence.words_and_commands(trial, include_terminal=True)
            return tuple(map(unwrap, words[:pivot + lag + 1]))

        readings = []
        for pulse in (left, right):
            public, charge = protected(panel, family, law, f'{seed}:pair:{lag}:{index}', 1,
                                       lambda trials, capability: enroll(trials, capability, pulse))
            readings.append(public)
            spend += charge
        first, second = readings
        if len(first) != pivot + lag + 1 or len(second) != len(first) or first[:pivot + 1] != second[:pivot + 1]:
            raise ValueError('the protected replay pair must share its complete pre-intervention history')
        pairs.append((first[-1], second[-1]))
    return pairs, spend


def invariant(policy, left, right, phase):
    width, step, _mapping = policy
    return left - step * ((left // step - phase) % width) == right - step * ((right // step - phase) % width)


def independent_checks(identity):
    family, law, draw = identity
    panel = FAMILIES[family]
    seed = f'engineering-command-readout:{family}:{draw}'

    def collect(trials, capability):
        fallback = trials.world.interface.fallback
        commands = tuple(sorted(set(capability.allowed_commands) - {fallback}))
        logger = DeadlineController(feedback.Uniform(commands, fallback, f'{seed}:random-commands'))
        read = feedback.evidence.words_and_commands
        first = [(*read(trial, include_terminal=True), raw)
                 for trial, raw in trials.gather(logger, FITTING, 'independent_command_source')]
        held = [(*read(trial, include_terminal=True), raw) for command in commands
                for trial, raw in trials.gather(DeadlineController(Hold(command, fallback)), 2, 'persistent_command_check')]
        return commands, reads(first, fallback), reads(held, fallback)

    (commands, uniform, persistent), charge = protected(panel, family, law, seed, FITTING + 8, collect)
    training, validation, persistence = (tape(paths, commands) for paths in (uniform[::2], uniform[1::2], persistent))
    evidence = []
    for index, lag in enumerate(LAGS):
        fitted = tuple(fields(training[0], training[1][:, index], len(commands))) if training is not None else ()
        surviving = [candidate for candidate in fitted if validation is not None
                     and check(candidate, validation[0], validation[1][:, index]) == 1.0]
        stable = [candidate for candidate in surviving if persistence is not None
                  and check(candidate, persistence[0], persistence[1][:, index]) == 1.0]
        evidence.append((lag, len(fitted), len(surviving), stable))
    return commands, charge, evidence


def compare(identity):
    family, law, draw = identity
    panel = FAMILIES[family]
    seed = f'engineering-command-readout:{family}:{draw}'
    commands, charge, evidence = independent_checks(identity)
    for lag, fitted, surviving, stable in evidence:
        contrasts, pulse_charge = matched_observations(panel, family, law, seed, commands, lag) if stable else ([], 0)
        supported = [(width, step, phase) for width, step, mapping in stable for phase in range(width)
                     if all(invariant((width, step, mapping), a, b, phase) for a, b in contrasts)]
        truth = (3, 85) if family == FERMENTER and law == 'observation' and lag == 1 else PHYSICAL_FIELDS.get(family, {}).get(lag)
        yield dict(family=family, law=law, draw=draw, lag=lag, charge=charge,
                   fitting_fields=fitted, independent_fields=surviving, persistent_fields=len(stable),
                   pulse_pairs=len(contrasts), pulse_charge=pulse_charge, unshifted_pulse_fields=sum(phase == 0 for _, _, phase in supported),
                   pulse_fields=len(supported), pulse_widths=' '.join(map(str, sorted({width for width, _, _ in supported}))),
                   pulse_divisors=' '.join(map(str, sorted({divider for _, divider, _ in supported}))),
                   pulse_phases=' '.join(map(str, sorted({phase for _, _, phase in supported}))),
                   true_factor_visible=truth is not None and any(candidate[:2] == truth for candidate in stable),
                   true_factor_confirmed=truth is not None and any(candidate[:2] == truth for candidate in supported),
                   stable_fields_sha256=sha256(json.dumps(stable, separators=(',', ':')).encode()).hexdigest())


def run(identity):
    return list(compare(identity))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--smoke', action='store_true')
    args = cli.parse_args()
    cases = product(FAMILIES, REGIMES, DRAWS[:1] if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(run, cases) for row in group])
