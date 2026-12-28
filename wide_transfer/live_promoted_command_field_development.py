"""Use independently checked command fields in the original live return screen."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import astuple, dataclass
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import live_unpaired_public_chart_development as build
from wide_transfer import promoted_command_field_development as coordinates


CONTROL, PROMOTED = ARMS = build.CHART, 'live_promoted_command_field'
MODE = 'promoted_command_field'
NAMESPACE = 'disclosed-live-promoted-command-field'
DRAWS = range(2310530, 2310538)
KINDS = ('stationary', 'aliased', 'misdirected', 'move_digit', 'move_digit_then_affine')
ORIGINAL_ATTEMPT, ORIGINAL_EXECUTABLE, ORIGINAL_RESTORE = build.Attempt, build.executable, build.restore
ORIGINAL_CHART, ORIGINAL_FIT = build.nominate_chart, build.pulse.fit_actor


@dataclass(frozen=True)
class Echo:
    width: int
    stride: int


class Policy(build.base.Policy):
    def __init__(self, field, chart, geometry, weights, commands, fallback):
        super().__init__(geometry, weights, commands, fallback)
        self.field, self.chart = field, chart

    def start(self, observation):
        reading = super().start(observation)
        return self.field.apply(reading if self.chart is None else self.chart.decode(reading))


def executable(candidate):
    actor = candidate.base
    if not isinstance(actor, Policy):
        return ORIGINAL_EXECUTABLE(candidate)
    chart = astuple(actor.chart) if actor.chart is not None else None
    payload = (astuple(actor.field), chart, actor.geometry.fields, tuple(actor.geometry.tags),
               tuple(map(tuple, actor.weights.tolist())), actor.commands)
    return (((build.live.TAG, MODE, payload), ()),)


def restore(underlying, reference, horizon, rules, *, evidence=False):
    tag, mode, payload = rules[0][0]
    if tag != build.live.TAG or mode != MODE:
        return ORIGINAL_RESTORE(underlying, reference, horizon, rules, evidence=evidence)
    digits, decoder, fields, tags, weights, commands = payload
    if decoder is not None:
        modulus, inverse, origin, lower, divider, width, labels = decoder
        decoder = build.pulse.Chart(modulus, inverse, origin, lower, divider, width, tuple(labels))
    field = coordinates.PromotedField(*digits)
    layout = build.base.Geometry(tuple(map(tuple, fields)), tags=tuple(tags))
    return build.live.DeadlineController(Policy(field, decoder, layout, np.asarray(weights),
                                                tuple(commands), reference.fallback))


def promote(chart, histories, commands, fallback, horizon):
    echo = isinstance(chart, Echo)
    if not echo:
        existing = ORIGINAL_FIT(chart, histories, commands, fallback, horizon)
        if existing is not None or chart is None:
            return existing
    decoded = []
    for words, actions, payout in histories:
        readings = tuple(map(coordinates.readout.unwrap, words))
        if not echo:
            readings = tuple(map(chart.decode, readings))
        active = [word for word, command in zip(readings[:len(actions)], actions, strict=True) if command in commands]
        if not active or any(type(word) is not int or word < 0 for word in active):
            return None
        decoded.append((readings, actions, payout))
    field = (chart.width, chart.stride if echo else chart.divider)
    mapping, actor = coordinates.promoted_fit(field, decoded, commands, horizon, fallback)
    return Policy(mapping, None if echo else chart, actor.geometry, actor.weights, actor.commands, actor.fallback)


class Attempt(ORIGINAL_ATTEMPT):
    def propose(self, trials, reference, commands, seed):
        start = len(self.events)
        fitted, recoded = False, False

        def chart(history, allowed, lags):
            existing = ORIGINAL_CHART(history, allowed, lags)
            if existing is not None:
                return existing
            if any(type(coordinates.readout.unwrap(word)) is not int for words, _, _ in history for word in words):
                return None
            digit = coordinates.echo(history, allowed, reference.fallback)
            return Echo(*digit) if digit is not None else None

        def fit(candidate, histories, allowed, fallback, horizon):
            nonlocal fitted, recoded
            actor = promote(candidate, histories, allowed, fallback, horizon)
            fitted = isinstance(actor, Policy)
            recoded = fitted and actor.chart is not None
            return actor

        with patch.object(build, 'nominate_chart', chart), patch.object(build.pulse, 'fit_actor', fit):
            program, reason = super().propose(trials, reference, commands, seed)
        if len(self.events) > start:
            self.events[-1].update(promoted_fitted=fitted, promoted_recoded=recoded,
                                   promoted_nominated=bool(program and program[0][0][1] == MODE))
        return program, reason


def collect(panel, identity, arm):
    if arm == CONTROL:
        return build.collect(panel, identity, arm, NAMESPACE)
    with patch.multiple(build, Attempt=Attempt, executable=executable, restore=restore):
        return build.collect(panel, identity, arm, NAMESPACE)


def disclosed_readout_edit(panel, family, kind):
    if kind not in ('move_digit', 'move_digit_then_affine'):
        return nullcontext()
    task = panel.TASKS[family]
    original = task.observe
    moved = coordinates.MovedField(coordinates.STRIDES[family])

    def observe(world, regime, active):
        if regime != 'observation' or not active:
            return original(world, regime, active)
        reading = moved.apply(original(world, 'stationary', active))
        return (29*reading + 713) % 1_000_003 if kind == 'move_digit_then_affine' else reading

    return patch.object(task, 'observe', observe)


def evaluate(case):
    family, kind, draw = case
    panel = coordinates.prior.FAMILIES[family]
    law = 'observation' if kind.startswith('move_digit') else kind
    identity = family, law, draw
    with disclosed_readout_edit(panel, family, kind):
        header, control = collect(panel, identity, CONTROL)
        matched, promoted = collect(panel, identity, PROMOTED)
    if header != matched:
        raise ValueError('both policies require identical scope, edit and assessment clocks')
    result = dict(header, arms={CONTROL: control, PROMOTED: promoted})
    rows = build.service.trace_receipts(result)
    for row in rows:
        arm = result['arms'][row['arm']]
        events = arm['binding_events']
        nominations = {event['start'] for event in events if event.get('promoted_nominated')}
        approved = [trial for trial in arm['trials'] if trial['start'] in nominations and trial['approval']]
        row.update(kind=kind, fitted=sum(bool(event.get('promoted_fitted')) for event in events),
                   recoded=sum(bool(event.get('promoted_recoded')) for event in events), nominated=len(nominations),
                   approved=len(approved), fresh=sum(trial['start'] >= result['switch'] and bool(trial['repair_challenges'])
                                                      for trial in approved),
                   cumulative=arm['cumulative_gain'], exposed=arm['exposed'],
                   assessment_loss=any(score['raw_loss'] for score in arm['scores'].values()))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    cases = product(coordinates.STRIDES, KINDS, DRAWS[:1] if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, cases) for row in group])
