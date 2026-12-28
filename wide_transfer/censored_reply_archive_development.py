"""Reuse a complete decision layout after a checked relabelling of its replies."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import permutations, product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import censored_reply_service_development as live
from wide_transfer.envelope_learner import DeadlineController


FRESH, REBIND = ARMS = 'fresh_censored_fit', 'censored_archive_rebind'
PASSIVE, FIT, OMISSION, SCREEN = 2, 6, 1, 3
BASE_RECONSIDER = live.reconsider
reader = live.reader
MINIMUM = PASSIVE + FIT + OMISSION + SCREEN + live.RESERVE


def alignment(episodes, returns, split, codebook, old_actions, source_count):
    y = np.asarray(returns) - mean(returns)
    choices = []
    for source, remap in product(range(source_count), permutations(range(3))):
        table = tuple(remap[old_action] for old_action in old_actions)
        matches = []
        seen = set()
        for responses, actions in episodes:
            valid = 0
            agreements = 0
            for received, actual in zip(responses, actions, strict=True):
                key = reader.category(received[source], reader.PRIMARY, split)
                if key in codebook:
                    valid += 1
                    agreements += table[codebook.index(key)] == actual
                    seen.add(key)
            matches.append(agreements / max(1, valid))
        if seen != set(codebook):
            continue
        x = np.asarray(matches) - mean(matches)
        norm = np.dot(x, x)
        if norm > 0:
            projected = max(0., float(np.dot(x, y))) / norm
            if projected > 0:
                choices.append((float(np.dot(y - projected * x, y - projected * x)), source, table))
    if not choices:
        return None
    _, source, table = min(choices)
    return source, reader.PRIMARY, split, codebook, table


def fast_candidate(trials, reference, capability, seed, archive, telemetry):
    rules, preceding_gain = archive
    _, _, (_, _, layout) = rules[0][0]
    _, mode, split, codebook, old_actions = layout
    if mode != reader.PRIMARY or len(codebook) != 3 or len(set(old_actions)) != 3:
        return ()
    preview = reader.prior.prior.probe.gather(trials, reference, PASSIVE, 'censored_archive_current_reference')
    frame = reader.prior.prior.cadence.boundaries(preview[0]) if preview else None
    if frame is None:
        return ()
    commands = reader.commands_from(preview, reference, capability)
    if len(commands) != 3:
        return ()
    actor = reader.Reader(reference, frame, commands, rng=Random(f'{seed}:censored-archive-alignment'))
    outcomes = trials.gather(DeadlineController(actor), FIT, 'censored_archive_randomized_returns')
    if len(outcomes) != FIT:
        return ()
    episodes = [reader.extract(actor, trial) for trial, _ in outcomes]
    proposed = alignment(episodes, [value for _, value in outcomes], split, codebook, old_actions, len(commands))
    if proposed is None:
        return ()
    omitted = reader.Reader(reference, frame, commands, omit=proposed[0])
    omission = reader.prior.prior.probe.gather(trials, omitted, OMISSION, 'censored_archive_source_omission')
    if omission is None or not reader.silence(omission[0], frame, proposed[0]):
        return ()
    start, request, quiet = frame
    policy = (((live.TAG, True, ((start, request, tuple(sorted(quiet))), commands, proposed)), ()),)
    candidate = live.restore(reference, trials.span - 1, policy)
    checked = trials.gather(candidate, SCREEN, 'censored_archive_independent_screen')
    if len(checked) != SCREEN:
        return ()
    threshold = max(live.RETAINED * preceding_gain, live.MIN_GAIN * (1 - trials.floor))
    if mean(value for _, value in checked) - trials.floor >= threshold:
        telemetry['rebound'] += 1
        return policy
    return ()


def reconsider(trials, reference, capability, seed, archive, *, telemetry, **options):
    if archive and archive[0][0][0][0] == live.TAG and trials.clean and trials.available() >= MINIMUM:
        start = trials.world.spent
        telemetry['quick_attempts'] += 1
        try:
            policy = fast_candidate(trials, reference, capability, seed, archive, telemetry)
            if policy or not trials.clean:
                return policy, 'censored_archive_rebound' if policy else 'unverified_censored_archive'
        finally:
            telemetry['quick_charge'] += trials.world.spent - start
    return BASE_RECONSIDER(trials, reference, capability, seed, archive, **options)


def compare(identity):
    family, law, draw = identity
    design = live.portfolio.PANELS[family]
    rows, shared = [], None
    for arm in ARMS:
        meter = dict(quick_attempts=0, rebound=0, quick_charge=0)
        handler = partial(reconsider, telemetry=meter) if arm == REBIND else BASE_RECONSIDER
        with patch.object(live, 'reconsider', handler):
            result, stats = live.run(design, identity, reader.PRIMARY)
        trace, = result.pop('arms').values()
        if shared is not None and shared != result:
            raise ValueError('the repair arms must share the registered world and clocks')
        shared = result
        row = dict(family=family, law=law, arm=arm, draw=draw, **meter)
        if trace.get('refused'):
            rows.append(dict(row, refused=True, spent=trace['spent']))
            continue
        repairs = [trial for trial in trace['trials'] if trial['approval'] and trial['route'] == live.TAG
                   and trial['start'] >= result['switch']]
        clocks = trace['scores']
        first = min(repairs, key=lambda trial: trial['finish'], default=None)
        rows.append(dict(row, refused=False, early=clocks['early']['gain'], sampled=clocks['sampled']['gain'],
                         final=clocks['final']['gain'], cumulative=trace['cumulative_gain'],
                         active=clocks['final']['active'], recertified=len(repairs), fresh_fit_charge=stats['charge'],
                         after_edit=first['finish'] - result['switch'] if first else None,
                         fit=first['fit_charge'] if first else None, audit=first['audit_charge'] if first else None,
                         raw=trace['any_raw_loss'], paid=trace['paid_loss'], scope=trace['scope_failure']))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=12)
    cli.add_argument('--families', nargs='+', default=(reader.disclosed.tasks.CENSORED, reader.disclosed.tasks.REFUSAL))
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cases = ((family, law, draw) for family, draw in product(args.families, range(args.first_draw, args.first_draw + args.draws))
             for law in live.portfolio.PANELS[family].regimes(family))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
