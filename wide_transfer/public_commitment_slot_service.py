"""Offer supported complete programs through the existing protected live audit."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import evidence_priority_transfer_external as preceding
from wide_transfer import joint_reply_transfer_external as latest
from wide_transfer import public_commitment_slot_development as slot
from wide_transfer import reply_pattern_live_development as baseline
from wide_transfer import variable_history_transfer_portfolio as routes
from wide_transfer.envelope_learner import DeadlineController


TAG = 'checked_complete_slot_replay'
REFERENCE, SHORT, FULL = ARMS = 'sealed_joint_reply', 'complete_replay_24', 'complete_replay_48'
FIT = {SHORT: 24, FULL: 48}
PASSIVE, SCREEN, ARCHIVE = baseline.prior.boundary.PASSIVE, 6, 6
RESERVE, MIN_GAIN, RETAINED = baseline.prior.boundary.RANDOM + 12, .10, .80
BASE_COLLECT, BASE_RESTORE, BASE_FALLBACK = baseline.BASE_COLLECT, baseline.BASE_RESTORE, baseline.fallback
NAMESPACE = 'disclosed-protected-complete-slot-replay'


def restore(reference, horizon, rules, *, evidence=False):
    tag, _, details = rules[0][0]
    if tag == TAG:
        schedule, choices = details
        return DeadlineController(slot.Schedule(reference, schedule, None, dict(choices)))
    return BASE_RESTORE(reference, horizon, rules, evidence=evidence)


def fit(trials, reference, capability, seed, current, reset_count, stats):
    if current is None or not trials.clean:
        return ()
    words, neutral = current
    schedule = slot.infer_opportunities(words, required=PASSIVE)
    commands = tuple(sorted(set(capability.allowed_commands) - set(neutral.ravel()) - {reference.fallback}))
    if not schedule or len(commands) != 3:
        return ()
    stats['timing_supported'] += 1
    if trials.available() < reset_count + SCREEN + RESERVE:
        stats['clock_declines'] += 1
        return ()

    rng = Random(f'{seed}:protected-slot-assignments')
    data = []
    for _ in range(reset_count):
        tape = tuple(rng.choice(commands) for _ in schedule)
        program = slot.Schedule(reference, schedule, tape)
        assignment = trials.sample(DeadlineController(program), 'randomized_complete_slot_program')
        if assignment is None:
            return ()
        trial, payout = assignment
        stats['randomized_resets'] += 1
        acted = tuple(action for age, (_, action, _) in enumerate(trial.trace) if age in program.schedule)
        if acted == tape:
            data.append((trial.observation[0], tape, payout - trials.floor))
    stats['complete_assignments'] += len(data)
    if len(data) != reset_count:
        return ()
    choices = tuple(sorted(slot.fit(data, commands, slot.REPLAY).items()))
    if not choices:
        return ()
    rules = (((TAG, True, (schedule, choices)), ()),)
    proposed = restore(reference, trials.span - 1, rules, evidence=True)
    checked = trials.gather(proposed, SCREEN, 'independent_slot_replay_screen')
    if (len(checked) == SCREEN and mean(payout for _, payout in checked) - trials.floor >= MIN_GAIN * (1-trials.floor)):
        stats['nominations'] += 1
        return rules
    return ()


def reconsider(trials, reference, capability, seed, archive, *, captured, reset_count, stats, **options):
    slot_archive = bool(archive and archive[0][0][0][0] == TAG)
    if archive and not slot_archive:
        return BASE_COLLECT(trials, reference, capability, seed, archive, **options)

    start = trials.world.spent
    try:
        if slot_archive:
            rules, prior_gain = archive
            if trials.available() >= ARCHIVE + RESERVE:
                stats['archive_attempts'] += 1
                actor = restore(reference, trials.span - 1, rules, evidence=True)
                checked = trials.gather(actor, ARCHIVE, 'slot_archive_return_check')
                if len(checked) == ARCHIVE and mean(value for _, value in checked) - trials.floor >= RETAINED * prior_gain:
                    stats['archive_rechecks'] += 1
                    return rules, 'policy_rechecked'
            if not trials.clean:
                return (), 'unverified_slot_archive'
        passive = captured.get(trials, {}).get('baseline')
        if passive is None and slot_archive and trials.available() >= PASSIVE + reset_count + SCREEN + RESERVE:
            passive = baseline.pure.probe.gather(trials, reference, PASSIVE, 'slot_archive_new_preview')
        rules = fit(trials, reference, capability, seed, passive, reset_count, stats)
        if rules or not trials.clean:
            return rules, 'slot_replay_candidate' if rules else 'unverified_slot_replay'
    finally:
        stats['route_charge'] += trials.world.spent - start
    return BASE_COLLECT(trials, reference, capability, seed, None, **options)


def fallback(trials, reference, capability, seed, archive, *, captured, pattern_stats, reset_count, stats, **options):
    next_route = partial(reconsider, captured=captured, reset_count=reset_count, stats=stats)
    with patch.object(baseline, 'BASE_COLLECT', next_route):
        return BASE_FALLBACK(trials, reference, capability, seed, archive,
                             captured=captured, pattern_stats=pattern_stats, **options)


def run(design, identity, arm, namespace=NAMESPACE):
    stats = dict(timing_supported=0, clock_declines=0, randomized_resets=0, complete_assignments=0,
                 nominations=0, archive_attempts=0, archive_rechecks=0, route_charge=0)
    with patch.object(baseline.patterns, 'FIT', 48):
        if arm == REFERENCE:
            result = baseline.run_case(design, identity, baseline.ARMS[1], namespace)
        else:
            with (patch.multiple(baseline, BASE_RESTORE=restore,
                                 fallback=partial(fallback, reset_count=FIT[arm], stats=stats)),
                  patch.object(baseline.prior, 'DECLARED_ROUTES', (*baseline.prior.DECLARED_ROUTES, TAG))):
                result = baseline.run_case(design, identity, baseline.ARMS[1], namespace)
    trace, = result['arms'].values()
    if not trace.get('refused'):
        trace['complete_slot_replay'] = stats
    return result


def compare(identity):
    family, law, draw = identity
    design = latest if family in latest.TASKS else preceding
    records = []
    shared, base_trace = None, None
    for arm in ARMS:
        result = run(design, identity, arm)
        trace, = result.pop('arms').values()
        if shared is None:
            shared = result
            base_trace = {key: value for key, value in trace.items() if key != 'complete_slot_replay'}
        elif result != shared:
            raise ValueError('compare complete slot policies on identical worlds and clocks')
        same = base_trace == {key: value for key, value in trace.items() if key != 'complete_slot_replay'}
        if trace.get('refused'):
            records.append(dict(family=family, law=law, draw=draw, arm=arm, refused=True, spent=trace['spent'],
                                same_as_reference=same))
            continue
        approvals = [t for t in trace['trials'] if t['approval'] and t['route'] == TAG]
        renewals = [t['finish'] - result['switch'] for t in approvals if t['start'] >= result['switch']]
        records.append(dict(family=family, law=law, draw=draw, arm=arm, refused=False, spent=trace['spent'],
                            same_as_reference=same,
                            **trace['complete_slot_replay'], early_gain=trace['scores']['early']['gain'],
                            final_gain=trace['scores']['final']['gain'], final_active=trace['scores']['final']['active'],
                            final_slot=routes.active_route(dict(result, arms={arm: trace}), arm, 'final') == TAG,
                            cumulative_gain=trace['cumulative_gain'], approved=len(approvals),
                            repair_delay=min(renewals, default=None), raw=trace['any_raw_loss'],
                            paid=trace['paid_loss'], scope_failure=trace['scope_failure']))
    return records


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=8)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--families', nargs='+', default=(*preceding.NOMINATIONS, *latest.NOMINATIONS))
    cli.add_argument('--laws', nargs='+', default=preceding.witnesses.LAWS)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cases = ((family, law, draw) for family, law, draw in
             product(args.families, args.laws, range(args.first_draw, args.first_draw + args.draws))
             if law in (latest if family in latest.TASKS else preceding).regimes(family))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
