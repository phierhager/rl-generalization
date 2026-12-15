"""Measure cheaper candidate repair after loss of a verified reply frame."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import completed_window_monitor_development as monitor


REFERENCE, WATCH, MARKERS = ARMS = 'existing_archive_and_watch', 'structural_watch', 'structural_watch_and_marker_repair'
NAMESPACE = 'disclosed-reply-marker-repair'
archive, live = monitor.portfolio.archive, monitor.portfolio.timing
reader = live.reader
BASE_FAST = archive.fast_candidate
PREVIEW, OMISSION, SCREEN = 2, 1, 3


def retarget(trials, reference, capability, archived):
    rules, preceding_gain = archived
    _, _, (old_frame, old_commands, layout) = rules[0][0]
    if layout[1] != reader.PRIMARY:
        return ()
    baseline = reader.prior.prior.probe.gather(trials, reference, PREVIEW, 'marker_repair_reference')
    frame = reader.prior.prior.cadence.boundaries(baseline[0]) if baseline else None
    if frame is None or frame[:2] == old_frame[:2]:
        return ()
    commands = reader.commands_from(baseline, reference, capability)
    if commands != old_commands:
        return ()
    source = layout[0]
    omitted = reader.Reader(reference, frame, commands, omit=source)
    samples = reader.prior.prior.probe.gather(trials, omitted, OMISSION, 'marker_repair_source_omission')
    if samples is None or not reader.silence(samples[0], frame, source):
        return ()
    start, request, passive = frame
    proposed = (((live.TAG, True, ((start, request, tuple(sorted(passive))), commands, layout)), ()),)
    actor = live.restore(reference, trials.span - 1, proposed)
    checked = trials.gather(actor, SCREEN, 'independent_marker_repair_gain')
    threshold = max(live.RETAINED * preceding_gain, live.MIN_GAIN * (1. - trials.floor))
    if len(checked) == SCREEN and mean(raw for _, raw in checked) - trials.floor >= threshold:
        return proposed
    return ()


def fast_candidate(trials, reference, capability, seed, prior, telemetry, *, observations, counters):
    if (observations['frame_alarms'] > counters['marker_attempts']
            and trials.available() >= archive.MINIMUM + PREVIEW + OMISSION + SCREEN):
        start = trials.world.spent
        counters['marker_attempts'] += 1
        proposed = retarget(trials, reference, capability, prior)
        counters['marker_charge'] += trials.world.spent - start
        if proposed or not trials.clean:
            counters['marker_nominations'] += bool(proposed)
            return proposed
    return BASE_FAST(trials, reference, capability, seed, prior, telemetry)


def compare(identity):
    family, law, draw = identity
    records, shared = [], None
    for arm in ARMS:
        watch = dict(completed_window_checks=0, contradictions=0, frame_alarms=0)
        counters = dict(marker_attempts=0, marker_nominations=0, marker_charge=0)
        renewal = monitor.monitored_renewal(watch) if arm != REFERENCE else monitor.BASE_RENEWAL
        advance = partial(fast_candidate, observations=watch, counters=counters) if arm == MARKERS else BASE_FAST
        with (patch.object(monitor.runtime, 'PressureMemoryRenewal', renewal), patch.object(archive, 'fast_candidate', advance)):
            result = monitor.portfolio.run(monitor.PANELS[family], identity, monitor.portfolio.REBIND, NAMESPACE)
        outcome, = result.pop('arms').values()
        if shared is not None and shared != result:
            raise ValueError('marker repair comparisons require matched environments and clocks')
        shared = result
        clocks, edit = outcome['scores'], result['switch']
        attempts = [t for t in outcome['trials'] if t['approval'] and t['route'] == live.TAG and t['start'] >= edit]
        repairs = [t['finish'] - edit for t in attempts]
        alarm = min((time - edit for time, _ in outcome['alarms'] if time >= edit), default=None)
        records.append(dict(family=family, law=law, draw=draw, arm=arm, **counters, **watch,
                            first_alarm=alarm, repair=min(repairs, default=None), early=clocks['early']['gain'],
                            final=clocks['final']['gain'], cumulative=outcome['cumulative_gain'],
                            active=clocks['final']['active'], raw=outcome['any_raw_loss'],
                            paid=outcome['paid_loss'], scope=outcome['scope_failure']))
    return records


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=16)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cases = ((family, law, draw) for family, draw in product(monitor.FAMILIES, range(args.first_draw, args.first_draw + args.draws))
             for law in monitor.PANELS[family].regimes(family))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
