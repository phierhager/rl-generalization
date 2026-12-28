"""Test short independent motion surveys when an archived goal is available."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from random import Random
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import cyclic_motion_service as cycle
from wide_transfer import event_motion_development as motion
from wide_transfer import event_motion_live_development as live
from wide_transfer import event_motion_service as service
from wide_transfer import event_segmented_feedback as events
from wide_transfer import packed_motion_recoding as packing
from wide_transfer import trailer_coordinate_development as coordinate


FULL = service.fit_local
RUN = service.run
FIT, VALIDATE = 18, 6
LABEL = 'event_motion_source'


def chart_check(layout, count, records, commands, parameters, tag):
    segments = tuple(events.segments(records, layout.cues))
    if len(segments) != VALIDATE or any(len(episode) != count for episode in segments):
        return False
    parts = tuple(part for episode in segments for part in episode)
    if any(len(words) >= layout.period + 3 for words, _ in parts):
        return False
    active = tuple(command for command in commands if command != layout.latch)
    if tag == service.history.TAG:
        model, ((affine, step, residue), _) = parameters
        decode = service.history.Axis(packing.Affine(*affine), step, residue).state
        start, selected, finish = service.history.windows(parts, layout, active, 8)
    else:
        model = parameters
        radix, seam = model[:2]
        decode = packing.Chart(radix, seam, packing.Affine(*model[8:])).decode
        start, selected, finish = coordinate.blocks(parts, layout, active, 8)
    if len(start) < 32:
        return False
    center, scale, effects = (np.asarray(component) for component in model[2:5])
    initial, final = (decode(points) - center for points in (start, finish))
    initial, final = initial / scale, final / scale
    forecast = initial.copy()
    for actions in selected.T:
        forecast = forecast @ effects[:2] + effects[2:][actions]
    error = np.square(forecast - final).mean()
    persistence = np.square(initial - final).mean()
    return bool(error <= .10 * persistence)


def target_model(plan, count, logs, commands):
    layout, parameters = events.fit(plan, count, logs, commands)
    if parameters is not None:
        tag = service.geometry.TAG if service.geometry.settled_targets(parameters) is not None else events.TAG
        return layout, parameters, tag
    estimate = service.history.fit(plan, count, logs, commands)
    return (*estimate, service.history.TAG) if estimate is not None else None


def short_fit(trials, reference, commands, seed, source, archive, *, goal_geometry):
    if not archive or not goal_geometry or not trials.clean or trials.available() < service.fitting.COLD[1]:
        return FULL(trials, reference, commands, seed, source, archive, goal_geometry=goal_geometry)
    discovered = events.identify(source, commands, verify_cues=True)
    if not discovered:
        return (), False
    plan, count = discovered
    active = tuple(action for action in commands if action != plan.latch)
    actor = cycle.discovery.base.exploration.Uniform(active, fallback=reference.fallback, seed=f'{seed}:{LABEL}')
    first = cycle.interventions.histories(trials, actor, FIT, LABEL)
    candidate = target_model(plan, count, first, commands) if len(first) == FIT else None
    validation = cycle.interventions.histories(trials, actor, VALIDATE, LABEL)
    if candidate is None or not chart_check(candidate[0], count, validation, commands, candidate[1], candidate[2]):
        extra = cycle.interventions.histories(trials, actor, service.fitting.COLD[1] - FIT - VALIDATE, LABEL)
        logs = first + validation + extra
        candidate = target_model(plan, count, logs, commands) if len(logs) == service.fitting.COLD[1] else None
    if candidate is None or not trials.clean:
        return (), False
    boundary, parameters, tag = candidate
    retained = service.recheck(trials, reference, service.rebound(archive, tag, boundary, parameters, count))
    if retained:
        return retained, True
    if not trials.clean or trials.available() < service.feedback.TRAIN + service.feedback.CHECK:
        return (), False
    fitted, _ = events.goals(trials, reference, boundary, count, parameters, seed,
                              controller=service.MODELS[tag].Controller, tag=tag)
    if not fitted:
        return (), False
    return service.program(tag, boundary, parameters, fitted[0][0][2][2], count), False


def case(identity):
    family, law, draw = identity
    layout = motion.Layout(True)
    seed = f'disclosed-short-motion-survey:{family}:{draw}'
    timing = live.evaluation.live
    clock = Random(f'{seed}:clocks')
    switch = clock.randint(*timing.EDIT)
    times = dict(early=switch + clock.randint(*timing.EARLY), sampled=switch + clock.randint(*timing.LATE),
                 final=switch + timing.WIDTH)
    width = layout.ceiling(family, law) - layout.families[family].baseline
    records = []
    for shortened in (False, True):
        with patch.multiple(service, run=partial(RUN, goal_geometry=True), fit_local=short_fit if shortened else FULL):
            history = live.collect(layout, family, law, switch, seed, service)
        with patch.object(live.scoring, 'restore', service.restore):
            outcome = live.evaluation.summarize(layout, family, law, seed, history, switch, times, width)
        fit = tuple(a['fitted'] for a in history['attempts'] if a['start'] >= switch)
        measurements = sum(sum(stage[0] == LABEL for stage in proof['source']) for proof in fit)
        records.append(dict(family=family, law=law, draw=draw, shortened=shortened, initial=outcome['initial'] is not None,
                            early=outcome['scores']['early']['gain'], final=outcome['scores']['final']['gain'],
                            active=outcome['scores']['final']['active'], cumulative=outcome['cumulative_gain'],
                            delay=outcome['duration'], measurements=measurements, recertified=outcome['recertified'],
                            reused=sum(a['reused'] for a in outcome['trials'][1:]),
                            raw=outcome['any_raw_loss'], paid=outcome['paid_loss'], scope=outcome['scope_failure']))
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    laws = ('observation',) if args.smoke else ('observation', 'objective', 'actions', 'misdirected')
    draws = (2098790,) if args.smoke else range(2098800, 2098808)
    families = motion.first.TRAILER, motion.second.SLOSH
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for batch in pool.map(case, product(families, laws, draws), chunksize=2) for row in batch])
