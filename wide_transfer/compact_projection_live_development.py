"""Fit a repair map from authenticated operating histories at withdrawal."""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import checked_signal_window_handoff_development as handoff
from wide_transfer import persistent_projection_live_development as short


live, projection = short.live, short.projection
NAMESPACE = 'disclosed-compact-projection-repair'
ARMS = 'fresh_short', 'operating_reference_16', 'operating_16', 'operating_reference_12', 'operating_12'
CHECKS, SHORT_ROWS, MIN_CONTRAST = 5, 12, .04


class Renewal(live.service.PressureMemoryRenewal):
    """Carry two authenticated, low-return operating pairs to immediate repair."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.repair_policy = None
        self.repair_recent = deque(maxlen=2)

    def pair_wrapper(self, pair):
        inherited = super().pair_wrapper(pair)

        def observe(native, checked, reference, policy, mode, order, score, floor):
            if policy is not self.repair_policy:
                self.repair_policy = policy
                self.repair_recent.clear()
            actor = getattr(policy, 'base', None)
            if mode != self.capability.catalogue.ordinary or not isinstance(actor, (live.maps.Table, live.simple.Constant)):
                return inherited(native, checked, reference, policy, mode, order, score, floor)
            report, history = handoff.reference_history(inherited, native, checked, reference, policy, mode,
                                                        order, score, floor)
            if history is None:
                self.repair_recent.clear()
            else:
                self.repair_recent.append(history)
                if len(self.repair_recent) == 2:
                    self.world.map_repair_handoff = self.world.spent, tuple(self.repair_recent)
            return report

        return observe


def assignments(commands, width, seed, compact):
    if not compact:
        return projection.assignment(commands, width, seed)
    rng = Random(seed)
    labels, values = list(range(4)), list(commands)
    rng.shuffle(labels)
    rng.shuffle(values)
    omit = rng.choice((1, 2, 3))
    rows = [tuple(values[projection.probes.multiply(rate, labels[i]) ^ offset] for i in range(width))
            for rate, offset in product(range(4), repeat=2) if rate != omit]
    rng.shuffle(rows)
    return rows


def fit(trials, reference, cap, seed, width, arm, counters):
    reserves = live.service.learner.prior.boundary
    commands = tuple(command for command in cap.allowed_commands if command != reference.fallback)
    compact = arm.endswith('_12')
    if compact and width > 3:
        return None
    rows = SHORT_ROWS if compact else projection.probes.RESETS
    if len(commands) != 4 or trials.available() < rows + CHECKS + reserves.PASSIVE + reserves.RANDOM + 12:
        return None
    start, table = trials.world.spent, ()
    fallback = live.simple.DeadlineController(reference)
    if arm.startswith('operating_reference_'):
        trials.gather(fallback, rows, 'matched_compact_reference')
    else:
        maps = assignments(commands, width, f'{seed}:operating-contrasts', compact)
        records = [trials.sample(live.maps.actor(choice, reference), 'operating_projection_fit') for choice in maps]
        if all(record is not None for record in records):
            paths = [live.maps.evidence.words_and_commands(trial, include_terminal=True) for trial, _ in records]
            x = np.asarray([live.maps.features(path, commands, width) for path in paths])
            contrasts = (x-x.mean(axis=0)).reshape(len(x), width, len(commands))
            contrasts -= contrasts.mean(axis=-1, keepdims=True)
            rank_threshold = width * (len(commands)-1) - 1
            smallest = np.linalg.svd(contrasts.reshape(len(x), -1), compute_uv=False)[rank_threshold]
            if smallest >= MIN_CONTRAST:
                gain = np.asarray([value-trials.floor for _, value in records])
                _, spread, _, weights = live.maps.fit(x, gain)
                table = tuple(commands[index] for index in (weights/spread).reshape(width, -1).argmax(axis=1))
            else:
                counters['unidentified'] += 1
    results = trials.gather(live.maps.actor(table, reference) if table else fallback, CHECKS, 'operating_projection_check')
    counters['charged'] += trials.world.spent-start
    counters['fitted'] += 1
    passed = len(results) == CHECKS and mean(value for _, value in results) - trials.floor >= live.simple.CHECK_GAIN*(1.-trials.floor)
    if table and passed:
        counters['proposed'] += 1
        return (((live.TAG, True, table), ()),)
    return ()


def collect(trials, reference, cap, seed, archive, *, use_signal, window_counts, mode, counts, arm, counters):
    invite = getattr(trials.world, 'map_repair_handoff', None)
    trials.world.map_repair_handoff = None
    old = getattr(trials.world, 'previous_passive_projection', None)
    if invite and old is not None and archive and invite[0] == trials.start:
        _, traces = invite
        rules, gain = archive
        tag = rules[0][0][0]
        if tag in (live.TAG, live.simple.TAG) and gain > 0. and max(raw for _, raw in traces) - trials.floor < .8 * gain:
            paths = [live.maps.evidence.words_and_commands(trial)[0] for trial, _ in traces]
            if all(len(row) == old.shape[1] and all(type(word) is int for word in row) for row in paths):
                counters['handoffs'] += 1
                width, _, _ = projection.qualify(old, np.asarray(paths))
                if width is not None:
                    counters['stable'] += 1
                    rules = fit(trials, reference, cap, seed, width, arm, counters)
                    if rules or not trials.clean:
                        return rules or (), 'operating_projection_repair' if rules else 'unverified_operating_projection'
                    if rules is not None:
                        return live.BASE_COLLECT(trials, reference, cap, seed, None,
                                                 use_signal=use_signal, window_counts=window_counts)
    return short.collect(trials, reference, cap, seed, archive, use_signal=use_signal, window_counts=window_counts,
                         mode=mode, counts=counts, variant='short_projection', extra=counters['short'])


def compare(identity):
    family, _, _ = identity
    design = live.recent if family in live.recent.NOMINATIONS else live.simple.disclosed.panel(family)
    rows = []
    for arm in ARMS:
        counters = dict(handoffs=0, stable=0, unidentified=0, charged=0, fitted=0, proposed=0,
                        short=dict(short_fits=0, short_charge=0, short_resets=0, short_proposals=0))
        acquire = partial(short.collect, variant='short_projection', extra=counters['short']) if arm == ARMS[0] else partial(
            collect, arm=arm, counters=counters)
        renewal = live.service.PressureMemoryRenewal if arm == ARMS[0] else Renewal
        with patch.object(live, 'collect', acquire), patch.object(live.service, 'PressureMemoryRenewal', renewal):
            case, _ = live.evaluate(design, identity, 'return_map', namespace=NAMESPACE)
        trace, = case['arms'].values()
        repairs = [trial['finish'] - case['switch'] for trial in trace['trials']
                   if trial['approval'] and trial['route'] == live.TAG and trial['start'] >= case['switch']]
        rows.append(dict(live.simple.summarize(identity, arm, case), map_repair=min(repairs, default=None),
                         **counters.pop('short'), **counters))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=8)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cohort = product(short.FAMILIES, live.recent.regimes(live.recent.tasks.WAVE),
                     range(args.first_draw, args.first_draw+args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cohort) for row in group])
