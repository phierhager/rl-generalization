"""Learn observation-action maps from full protected returns and occupancy contrasts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import evidence_selected_control as evidence
from wide_transfer import pressure_memory_transfer_external as disclosed
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.envelope_panel import REGIMES as ORDINARY
from wide_transfer.projected_delayed_control import ridge_fit


WIDTHS = 1, 2, 3, 4, 5, 7, 8, 11, 13
REPEATS, CHECK, ASSESS = 8, 5, 16
FOLDS = slice(None, None, 3), slice(1, None, 3), slice(2, None, 3)
MAX_ERROR_RATIO, RIDGE = .75, .004


class Table:
    guards, table = {}, {}

    def __init__(self, choices, fallback):
        self.choices, self.fallback, self.representation = choices, fallback, self

    @staticmethod
    def start(observation):
        return observation[0] if isinstance(observation, tuple) else observation

    def advance(self, _state, _command, observation):
        return self.start(observation)

    def action(self, state, _remaining, abort=False):
        if abort or type(state) is not int:
            return self.fallback
        return self.choices[state % len(self.choices)]

    def contradiction(self, _state, _command, _result):
        return False


def actor(table, reference):
    return DeadlineController(Table(table, reference.fallback))


def features(pair, commands, width):
    words, actions = pair
    counts = np.zeros((width, len(commands)))
    for word, action in zip(words[:-1], actions, strict=True):
        if type(word) is int and action in commands:
            counts[word % width, commands.index(action)] += 1
    return counts.ravel() / max(1, len(actions))


def fit(x, y):
    center = x.mean(axis=0)
    spread = x.std(axis=0).clip(.04)
    design = (x - center) / spread
    intercept = y.mean()
    weights = ridge_fit(design, (y - intercept)[:, None], RIDGE).ravel()
    return center, spread, intercept, weights


def forecast(x, model):
    center, spread, intercept, weights = model
    return (((x - center) / spread) @ weights + intercept).clip(0., 1.)


def nominate(records, commands, floor):
    train, select, check = FOLDS
    paths = [evidence.words_and_commands(trial, include_terminal=True) for trial, _ in records]
    y = np.asarray([value-floor for _, value in records])
    candidates = []
    for width in WIDTHS:
        x = np.asarray([features(path, commands, width) for path in paths])
        if (np.count_nonzero(x[train], axis=0) < 3).any():
            continue
        fitted = fit(x[train], y[train])
        loss = float(np.square(forecast(x[select], fitted) - y[select]).mean())
        candidates.append((loss, width, fitted, x))
    if not candidates:
        return (), None, None
    _, width, model, x = min(candidates, key=lambda candidate: candidate[:2])
    baseline = float(np.square(y[check] - y[train].mean()).mean())
    ratio = float(np.square(forecast(x[check], model) - y[check]).mean()) / baseline if baseline else None
    if ratio is None or ratio > MAX_ERROR_RATIO:
        return (), width, ratio
    _, spread, _, weights = fit(x, y)
    directions = (weights / spread).reshape(width, len(commands))
    table = tuple(commands[index] for index in directions.argmax(axis=1))
    return table, width, ratio


def response(trials, reference, table, count, stage):
    records = trials.gather(actor(table, reference), count, stage)
    return mean(value for _, value in records) if len(records) == count else None


def assess(family, law, seed, table):
    world = disclosed.Episodes(family, law, 0, f'{seed}:assessment')
    try:
        cap, reference = world.pressure_capability(), disclosed.reference(world)
        limit = ASSESS * (world.interface.horizon + 1)
        trials = evidence.Trials(world, cap, limit, world.baseline, lambda _: world.raw)
        value = response(trials, reference, table, ASSESS, 'independent_assessment')
        if value is None or not trials.clean:
            raise ValueError('complete each independently paired pure-law assessment')
        return value, world.spent
    finally:
        world.close()


def evaluate(identity, *, repeats=REPEATS):
    family, law, draw = identity
    seed = f'disclosed-terminal-occupancy:{family}:{draw}'
    world = disclosed.Episodes(family, law, 0, seed)
    try:
        cap, reference = world.pressure_capability(), disclosed.reference(world)
        commands = tuple(command for command in cap.allowed_commands if command != reference.fallback)
        count = len(WIDTHS) * repeats + len(commands) * CHECK + CHECK
        trials = evidence.Trials(world, cap, count * (world.interface.horizon + 1), world.baseline, lambda _: world.raw)
        rng = Random(f'{seed}:assignment')
        widths = list(WIDTHS) * repeats
        rng.shuffle(widths)
        with patch.object(world, 'discovery_scope', True):
            bank = [tuple(rng.choice(commands) for _ in range(width)) for width in widths]
            sample = [trials.sample(actor(table, reference), 'randomized_context_map') for table in bank]
            if len(sample) != len(bank) or any(item is None for item in sample):
                raise ValueError('validate the complete protected fitting stream')
            table, width, error = nominate(sample, commands, trials.floor)
            constant_scores = [response(trials, reference, (command,), CHECK, 'constant_selection') for command in commands]
            if any(value is None for value in constant_scores):
                raise ValueError('validate the complete constant screening stream')
            incumbent = commands[max(range(len(commands)), key=constant_scores.__getitem__)]
            value = response(trials, reference, table, CHECK, 'context_map_selection') if table else None
        if not trials.clean:
            raise ValueError('complete the paired fit before its independent assessment')
        baseline, baseline_charge = assess(family, law, seed, (incumbent,))
        selected, assessment_charge = assess(family, law, seed, table) if value is not None else (None, 0)
        width_gain = disclosed.ceiling(family, law) - world.baseline
        return dict(family=family, law=law, draw=draw, projection=width, error_ratio=error,
                    learned_map=str(table), constant_command=incumbent, constant_gain=(baseline-world.baseline)/width_gain,
                    assessed_map=selected is not None, map_gain=(selected-world.baseline)/width_gain if selected is not None else None,
                    interactions=world.spent, assessment_charge=baseline_charge+assessment_charge)
    finally:
        world.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=8)
    parser.add_argument('--repeats', type=int, default=REPEATS)
    parser.add_argument('--wave-only', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    names = (disclosed.tasks.WAVE,) if args.wave_only else tuple(disclosed.NOMINATIONS)
    cohort = product(names, ORDINARY, range(args.first_draw, args.first_draw + args.draws))
    run = partial(evaluate, repeats=args.repeats)
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, list(pool.map(run, cohort)))
