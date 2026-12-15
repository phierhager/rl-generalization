"""Reuse a checked projection to shorten live reward fitting after withdrawal."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import checked_return_map_development as live
from wide_transfer import persistent_projection_repair_development as projection
from wide_transfer import recovery_time_accounting as timing


NAMESPACE = 'disclosed-live-projection-reuse'
FAMILIES = live.recent.tasks.WAVE, live.recent.tasks.NATIVE, live.BEACON, live.simple.disclosed.STORAGE
BASE_COLLECT, BASE_DISCOVER = live.collect, live.discover
RECHECK = 5
ARMS = 'long_fit', 'short_reference', 'short_projection'


def fit_short(trials, reference, cap, seed, width, *, reference_only, counts):
    reserves = live.service.learner.prior.boundary
    planned, reserve = projection.probes.RESETS, reserves.PASSIVE + reserves.RANDOM + 12
    if trials.available() < planned + RECHECK + reserve:
        return None
    commands = tuple(command for command in cap.allowed_commands if command != reference.fallback)
    if len(commands) != 4:
        return None
    start, index = trials.world.spent, len(trials.receipts)
    safe = live.simple.DeadlineController(reference)
    table = ()
    if reference_only:
        trials.gather(safe, planned, 'reference_at_short_projection')
    else:
        choices = projection.assignment(commands, width, f'{seed}:live-reused-projection')
        paths = [trials.sample(live.maps.actor(choice, reference), 'retained_projection_fit') for choice in choices]
        if all(record is not None for record in paths):
            observations = [live.maps.evidence.words_and_commands(trial, include_terminal=True) for trial, _ in paths]
            data = np.asarray([live.maps.features(path, commands, width) for path in observations])
            gain = np.asarray([value-trials.floor for _, value in paths])
            _, spread, _, weights = live.maps.fit(data, gain)
            table = tuple(commands[point] for point in (weights/spread).reshape(width, -1).argmax(axis=1))
    values = trials.gather(live.maps.actor(table, reference) if table else safe, RECHECK, 'short_projection_check')
    counts['short_fits'] += 1
    counts['short_charge'] += trials.world.spent-start
    counts['short_resets'] += len(trials.receipts)-index
    passes = len(values) == RECHECK and mean(value for _, value in values) - trials.floor >= live.simple.CHECK_GAIN*(1.-trials.floor)
    if table and passes:
        counts['short_proposals'] += 1
        return (((live.TAG, True, table), ()),)
    return ()


def collect(trials, reference, cap, seed, archive, *, use_signal, window_counts, mode, counts, variant, extra):
    evidence = live.service.cadence.evidence
    original_gather = evidence.gather
    recent = None
    old = getattr(trials.world, 'previous_passive_projection', None)

    def capture(source, actor, count, stage):
        nonlocal recent
        observations = original_gather(source, actor, count, stage)
        if source is trials and stage == 'preview_reference' and observations is not None:
            recent = observations[0]
            if old is None and archive is None:
                trials.world.previous_passive_projection = recent
        return observations

    def discover(source, actor, capability, random_seed, *, placebo, counts):
        if variant != 'long_fit' and old is not None and recent is not None and archive:
            width, _, _ = projection.qualify(old, recent[:projection.RECHECK])
            if width is not None:
                proposal = fit_short(source, actor, capability, random_seed, width,
                                     reference_only=variant == 'short_reference', counts=extra)
                if proposal is not None or not source.clean:
                    return proposal or ()
        return BASE_DISCOVER(source, actor, capability, random_seed, placebo=placebo, counts=counts)

    with patch.object(evidence, 'gather', capture), patch.object(live, 'discover', discover):
        return BASE_COLLECT(trials, reference, cap, seed, archive, use_signal=use_signal, window_counts=window_counts,
                            mode=mode, counts=counts)


def run_arm(design, identity, arm):
    extra = dict(short_fits=0, short_charge=0, short_resets=0, short_proposals=0)
    with patch.object(live, 'collect', partial(collect, variant=arm, extra=extra)):
        case, _ = live.evaluate(design, identity, 'return_map', namespace=NAMESPACE)
    return case, extra


def compare(identity):
    family, _, _ = identity
    design = live.recent if family in live.recent.NOMINATIONS else live.simple.disclosed.panel(family)
    rows = []
    for arm in ARMS:
        case, extra = run_arm(design, identity, arm)
        trace, = case['arms'].values()
        repairs = [trial['finish'] - case['switch'] for trial in trace['trials']
                   if trial['approval'] and trial['route'] == live.TAG and trial['start'] >= case['switch']]
        rows.append(dict(live.simple.summarize(identity, arm, case), map_repair=min(repairs, default=None), **extra))
    return rows


def recorded_wave_repair(draw):
    family = live.recent.tasks.WAVE
    case, extra = run_arm(live.recent, (family, 'objective', draw), 'short_projection')
    arm, = case['arms']
    early, final, allowance, audit = next(timing.recorded_costs([case], arm))
    return dict(draw=draw, early_gain=early, final_repaired_gain=final, available_at_repair_start=allowance,
                audit_charge=audit, short_charge=extra['short_charge'], unspent_before_early=allowance-audit)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=8)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--timing-wave-objective', action='store_true',
                        help='replay and measure early fitting allowances for the wave objective edit')
    args = parser.parse_args()
    draws = range(args.first_draw, args.first_draw+args.draws)
    with ProcessPoolExecutor(max_workers=4) as pool:
        if args.timing_wave_objective:
            write_csv(args.output, list(pool.map(recorded_wave_repair, draws)))
        else:
            cohort = product(FAMILIES, live.recent.regimes(live.recent.tasks.WAVE), draws)
            write_csv(args.output, [row for group in pool.map(compare, cohort) for row in group])
