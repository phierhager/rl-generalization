"""Validate a compact set of archived reply and command alignments after an edit."""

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
from wide_transfer import calibrated_parity_archive_development as align
from wide_transfer import separated_contextual_replies_service as previous
from wide_transfer.envelope_learner import DeadlineController


REFERENCE, PRIMARY = ARMS = 'fresh_context_fit', 'rebind_context_archive'
PASSIVE, FIT, CHECK = 2, 8, 12
RETENTION, MINIMUM = .8, .1
NAMESPACE = 'disclosed-live-contextual-reply-rebinding'
BASE_RECONSIDER = previous.reconsider
reply = previous.reply


def compile_archive(layout):
    fields, decisions = layout
    indexed = np.empty(len(align.WORDS), dtype=np.int8)
    labels = align.binding.indices(align.WORDS, fields)
    indexed[align.WORD_INDEX] = np.asarray(decisions)[labels]
    return align.retarget(indexed)


def search(trials, reference, spec, bank, seed, gain):
    frame, commands, roots, labels, expected = spec
    reader = reply.Reader(reference, frame, commands, roots, labels, rng=Random(f'{seed}:rebind-comparisons'))
    data, acts, payout, incomplete = [], [], [], 0
    for _ in range(FIT):
        record = trials.sample(DeadlineController(reader), 'context_archive_randomized_commitments')
        if record is None:
            return ()
        trial, value = record
        features, actions = reply.read_commitments(reader, trial)
        if len(features) != expected:
            incomplete += 1
            if incomplete >= 2:
                return ()
            continue
        data.append(features)
        acts.append(actions)
        payout.append(value-trials.floor)
    words = align.binding.indices(np.asarray(data), (0, 1, 2, 3))
    table = align.nominate(bank, words, np.asarray(acts), np.asarray(payout))
    start, request, passive = frame
    details = ((start, request, tuple(sorted(passive))), commands, roots, labels, ((0, 1, 2, 3), tuple(map(int, table))))
    policy = (((previous.TAG, True, details), ()),)
    actor = previous.restore(reference, trials.span-1, policy, evidence=True)
    verified = trials.gather(actor, CHECK, 'context_archive_independent_gain')
    if (len(verified) == CHECK and mean(raw for _, raw in verified)-trials.floor >= max(RETENTION*gain, MINIMUM*(1.-trials.floor))):
        return policy
    return ()


def quick_spec(trials, reference, details):
    frame, commands, roots, labels, _ = details
    current = reply.prior.probe.gather(trials, reference, PASSIVE, 'context_archive_marker_recheck')
    if current is None:
        return None
    detected = reply.prior.cadence.boundaries(current[0])
    if detected is None or detected[:2] != frame[:2] or not set(current[0][:, 0]) <= set(roots):
        return None
    counted = {sum(word == frame[1] for word in path) for path in current[0]}
    if len(counted) != 1 or not reply.verified_source(trials, reference, frame, commands, roots):
        return None
    expected, = counted
    return frame, commands, roots, labels, expected


def reconsider(trials, reference, capability, seed, archive, *, captured, stats, **options):
    base = partial(BASE_RECONSIDER, captured=captured, stats=stats, **options)
    if not archive or archive[0][0][0][0] != previous.TAG:
        return base(trials, reference, capability, seed, archive)
    if trials.available() < PASSIVE+3*reply.OMISSIONS+FIT+CHECK+previous.RESERVE:
        return base(trials, reference, capability, seed, archive)

    rules, previous_gain = archive
    _, _, details = rules[0][0]
    started = trials.world.spent
    policy, fresh = (), None
    try:
        quoted = previous.restore(reference, trials.span-1, rules, evidence=True)
        supports = trials.gather(quoted, 4, 'context_archive_retention_check')
        if len(supports) == 4 and mean(raw for _, raw in supports)-trials.floor >= RETENTION*previous_gain:
            stats['archive_rechecks'] += 1
            return rules, 'policy_rechecked'
        bank = compile_archive(details[-1])
        needed = FIT+CHECK+previous.RESERVE
        if trials.clean and trials.available() >= PASSIVE+3*reply.OMISSIONS+needed:
            spec = quick_spec(trials, reference, details)
            if spec is not None:
                policy = search(trials, reference, spec, bank, seed, previous_gain)
                stats['quick_scope'] = stats.get('quick_scope', 0) + 1
        if not policy and trials.clean and trials.available() >= reply.PASSIVE+reply.SURVEY+3*reply.OMISSIONS+needed:
            fresh = reply.prior.probe.gather(trials, reference, reply.PASSIVE, 'context_archive_new_reference')
            spec, _ = reply.acquire(trials, reference, capability, fresh)
            if spec is not None:
                policy = search(trials, reference, spec, bank, f'{seed}:new-evidence', previous_gain)
        if policy:
            stats['rebound_nominations'] = stats.get('rebound_nominations', 0) + 1
            return policy, 'context_archive_rebound'
        if not trials.clean:
            return (), 'unverified_context_archive'
    finally:
        stats['charge'] += trials.world.spent-started
    if fresh is not None:
        captured.setdefault(trials, {})['baseline'] = fresh
    return base(trials, reference, capability, seed, None)


def compare(identity):
    family, law, draw = identity
    records, shared = [], None
    for arm in ARMS:
        renew = reconsider if arm == PRIMARY else BASE_RECONSIDER
        with patch.object(previous, 'reconsider', renew), patch.object(previous, 'NAMESPACE', NAMESPACE):
            world = previous.run(reply.PANELS[family], identity, previous.PRIMARY)
        trace, = world.pop('arms').values()
        if shared is not None and world != shared:
            raise ValueError('compare archive repair on the same world and edit clocks')
        shared = world
        fits = [t for t in trace['trials'] if t['approval'] and t['route'] == previous.TAG and t['start'] >= world['switch']]
        alarms = [when-world['switch'] for when, _ in trace['alarms'] if when >= world['switch']]
        first = min(fits, key=lambda t: t['finish'], default=None)
        counts = trace['separated_contextual_replies']
        records.append(dict(family=family, law=law, draw=draw, arm=arm, rebound=counts.get('rebound_nominations',0),
                            quick_scope=counts.get('quick_scope',0), final_active=trace['scores']['final']['active'],
                            early_gain=trace['scores']['early']['gain'], final_gain=trace['scores']['final']['gain'],
                            cumulative_gain=trace['cumulative_gain'], charge=counts['charge'],
                            first_alarm=min(alarms,default=None), first_repair=first['finish']-world['switch'] if first else None,
                            fit_charge=first['fit_charge'] if first else None, audit_charge=first['audit_charge'] if first else None,
                            raw=trace['any_raw_loss'], paid=trace['paid_loss'], scope=trace['scope_failure']))
    return records


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=8)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    member = reply.parity.tasks.REPORTS
    laws = reply.PANELS[member].regimes(member)
    cases = product((member,),laws,range(args.first_draw,args.first_draw+args.draws))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(compare,cases) for row in group])
