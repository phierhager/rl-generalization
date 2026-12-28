"""Gate return-map discovery on existing public histories and trial support."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean, median
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import checked_pressure_memory_service as service
from wide_transfer import pressure_memory_transfer_external as recent
from wide_transfer import return_occupancy_development as maps
from wide_transfer import simple_policy_screen_development as simple
from wide_transfer.verify_coherent_window_transfer import BEACON


NAMESPACE = 'disclosed-live-return-conditioned-action-map'
TAG = 'checked_return_conditioned_actions'
MIN_DISTINCT_SHARE = .40
FAMILIES = (*recent.NOMINATIONS, BEACON, simple.disclosed.STORAGE)
BASE_COLLECT = service.collect


def restore(reference, horizon, rules, *, evidence=False):
    tag, _, table = rules[0][0]
    return maps.actor(table, reference) if tag == TAG else simple.restore(reference, horizon, rules, evidence=evidence)


def discover(trials, reference, cap, seed, *, placebo, counts):
    boundary = service.learner.prior.boundary
    reserve = boundary.PASSIVE + boundary.RANDOM + 12
    planned = len(maps.WIDTHS) * maps.REPEATS
    if trials.available() < planned + maps.CHECK + reserve:
        return ()
    start, original_count = trials.world.spent, len(trials.receipts)
    commands = tuple(command for command in cap.allowed_commands if command != reference.fallback)
    safe = simple.DeadlineController(reference)
    candidate = ()
    if placebo:
        trials.gather(safe, planned, 'reference_at_map_fit')
    else:
        rng = Random(f'{seed}:live-occupancy-assignment')
        widths = list(maps.WIDTHS) * maps.REPEATS
        rng.shuffle(widths)
        records = []
        for width in widths:
            choice = tuple(rng.choice(commands) for _ in range(width))
            record = trials.sample(maps.actor(choice, reference), 'randomized_context_map')
            if record is None:
                break
            records.append(record)
        if len(records) == planned:
            candidate, _, _ = maps.nominate(records, commands, trials.floor)
    values = trials.gather(maps.actor(candidate, reference) if candidate else safe, maps.CHECK, 'complete_map_check')
    counts['map_trials'] += len(trials.receipts) - original_count
    counts['map_charge'] += trials.world.spent - start
    passed = len(values) == maps.CHECK and mean(raw for _, raw in values) - trials.floor >= simple.CHECK_GAIN * (1.-trials.floor)
    return (((TAG, True, candidate), ()),) if candidate and passed else ()


def recheck(trials, reference, archive):
    rules, gain = archive
    controller = restore(reference, trials.span-1, rules, evidence=True)
    records = trials.gather(controller, maps.CHECK, 'return_map_archive_recheck')
    return len(records) == maps.CHECK and mean(raw for _, raw in records) - trials.floor >= .8 * gain


def collect(trials, reference, cap, seed, archive, *, use_signal, window_counts, mode, counts):
    owned = archive is not None and archive[0][0][0][0] in (simple.TAG, TAG)
    if archive and not owned:
        return BASE_COLLECT(trials, reference, cap, seed, archive, use_signal=use_signal, window_counts=window_counts)
    evidence = service.cadence.evidence
    gather, samples = evidence.gather, service.learner.prior.boundary.PASSIVE
    baseline = gather(trials, reference, samples, 'preview_reference')
    if not trials.clean:
        return (), 'unverified_public_history'
    if baseline is not None and median(len(set(row)) / len(row) for row in baseline[0]) >= MIN_DISTINCT_SHARE:
        counts['activity_gates'] += 1
        if owned and recheck(trials, reference, archive):
            return archive[0], 'policy_rechecked'
        proposed = simple.screen(trials, reference, cap, None) if trials.clean else ()
        if proposed or not trials.clean:
            return proposed, 'constant_candidate' if proposed else 'unverified_constant'
        if mode != 'simple':
            proposed = discover(trials, reference, cap, seed, placebo=mode == 'reset_control', counts=counts)
            if proposed or not trials.clean:
                return proposed, 'return_map_candidate' if proposed else 'unverified_return_map'

    def cached(source, actor, count, stage):
        if source is trials and count == samples and stage in ('preview_reference', 'asynchronous_reference'):
            return baseline
        return gather(source, actor, count, stage)

    with patch.object(evidence, 'gather', cached):
        return BASE_COLLECT(trials, reference, cap, seed, None, use_signal=use_signal, window_counts=window_counts)


def evaluate(design, identity, mode, *, namespace=NAMESPACE):
    counts = dict(activity_gates=0, map_trials=0, map_charge=0)
    if mode == 'frozen':
        return service.evaluate(design, identity, service.PRIMARY, namespace), counts
    routes = (*service.learner.prior.DECLARED_ROUTES, simple.TAG, TAG)
    with (patch.object(service, 'collect', partial(collect, mode=mode, counts=counts)),
          patch.object(service.cadence_service, 'restore', restore),
          patch.object(service.learner.prior, 'DECLARED_ROUTES', routes)):
        return service.evaluate(design, identity, service.PRIMARY, namespace), counts


def compare(identity):
    family, _, _ = identity
    design = recent if family in recent.NOMINATIONS else simple.disclosed.panel(family)
    rows = []
    for mode in ('frozen', 'simple', 'reset_control', 'return_map'):
        result, stats = evaluate(design, identity, mode)
        trace, = result['arms'].values()
        maps_released = [trial for trial in trace['trials'] if trial['approval'] and trial['route'] == TAG]
        rows.append(dict(simple.summarize(identity, mode, result), map_releases=len(maps_released),
                         map_repairs=sum(trial['start'] >= result['switch'] for trial in maps_released), **stats))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=6)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cohort = product(FAMILIES, recent.regimes(recent.tasks.WAVE), range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cohort) for row in group])
