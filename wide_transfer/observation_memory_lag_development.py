"""Compare a protected design that varies which public memory lag it excites."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib import import_module
from itertools import cycle
from pathlib import Path
from random import Random
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import observation_latent_excitation_development as original
from wide_transfer.observation_binding_transfer_tasks import PARCEL
from wide_transfer.observation_refit_transfer_tasks import LINKAGE
from wide_transfer.scope_monitor_tasks import KEEP


NAMESPACE = 'disclosed-protected-memory-lag-assignments'
ENGINEERING, DRAWS = 2292299, tuple(range(2292300, 2292312))
SHORT, BALANCED, POOLED = 'short_lag', 'balanced_lags', 'pooled'
ALIGNED = 'public_witness_aligned'
LAGS = (2, 4, 6, 8)
TARGETS = ((PARCEL, 'observation'), (LINKAGE, 'observation'))


class BalancedLags(original.Coordinated):
    """Use one shared lag throughout each reset and balance lags across resets."""

    def __init__(self, commands, fallback, seed):
        super().__init__(commands, fallback, seed)
        order = list(LAGS)
        Random(f'{seed}:memory-lag-order').shuffle(order)
        self.lag_schedule = cycle(order)

    def start(self, observation):
        word, _, _, _ = super().start(observation)
        self.lag = next(self.lag_schedule)
        return word, None, ()

    def advance(self, state, _command, observation):
        current, _, history = state
        following = original.binding.model.unwrap(observation)
        if following != current:
            history = (current, *history[:LAGS[-1] - 1])
        return following, current, history

    def action(self, state, remaining, abort=False):
        word, previous, history = state
        earlier = history[self.lag - 1] if len(history) >= self.lag else None
        return super().action((word, previous, None, earlier), remaining, abort)


class WitnessAligned:
    """Supply an evaluator-only positive control for decision-relevant exploration."""

    guards, table = {}, {}

    def __init__(self, commands, fallback, seed, *, task, law):
        self.representation, self.fallback = self, fallback
        self.witness = original.controls.PublicPolicy(task, law)
        self.commands = tuple(command for command in commands if command != KEEP)
        if not self.commands:
            raise ValueError('witness-aligned exploration needs an available alternative command')
        order = list(range(len(self.commands)))
        Random(f'{seed}:witness-command-order').shuffle(order)
        self.schedule = cycle(order)

    def start(self, observation):
        shift = next(self.schedule)
        rotated = self.commands[shift:] + self.commands[:shift]
        self.mapping = dict(zip(self.commands, rotated, strict=True))
        return self.witness.start(original.binding.model.unwrap(observation))

    def advance(self, state, command, observation):
        return self.witness.advance(state, command, original.binding.model.unwrap(observation))

    def action(self, state, remaining, abort=False):
        if abort:
            return self.fallback
        command = self.witness.action(state, remaining)
        return self.mapping.get(command, command)


def compare(case):
    name, (family, law, _) = case
    with patch.object(original, 'NAMESPACE', NAMESPACE):
        fixed = original.evaluate(case)
        with patch.object(original, 'Coordinated', BalancedLags):
            balanced = original.evaluate(case)
        if (family, law) in TARGETS:
            task = import_module(name).TASKS[family]
            with patch.object(original, 'Coordinated', partial(WitnessAligned, task=task, law=law)):
                aligned = original.evaluate(case)
        else:
            aligned = ()
    records = []
    for old, new in zip(fixed, balanced, strict=True):
        if old['assignment'] == original.RAW:
            if old != new:
                raise ValueError('the unchanged pooled arms must reproduce their matched histories')
            records.append(dict(old, logger=POOLED))
        else:
            records.extend((dict(old, logger=SHORT), dict(new, logger=BALANCED)))
    if aligned:
        for old, diagnostic in zip(fixed, aligned, strict=True):
            if old['assignment'] == original.RAW:
                if old != diagnostic:
                    raise ValueError('the witness diagnostic must preserve the pooled histories')
            else:
                records.append(dict(diagnostic, logger=ALIGNED))
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=len(DRAWS))
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        roster = original.cases(args.first_draw, args.draws)
        write_csv(args.output, [row for group in pool.map(compare, roster) for row in group])
