"""Offer attributed contextual replies through the existing protected live audit."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import reply_pattern_live_development as baseline
from wide_transfer import separated_contextual_replies_development as reply
from wide_transfer import variable_history_transfer_portfolio as routes
from wide_transfer.envelope_learner import DeadlineController


REFERENCE, PRIMARY = ARMS = 'previous_joint_reply', 'separated_contextual_replies'
TAG = 'checked_separated_contextual_replies'
NAMESPACE = 'disclosed-live-separated-contextual-replies'
FIT, SCREEN, ARCHIVE = 32, 6, 6
RESERVE = baseline.prior.boundary.RANDOM + 12
BASE_COLLECT, BASE_RESTORE, BASE_FALLBACK = baseline.BASE_COLLECT, baseline.BASE_RESTORE, baseline.fallback


def restore(reference, horizon, rules, *, evidence=False):
    tag, _, details = rules[0][0]
    if tag == TAG:
        frame, commands, roots, labels, layout = details
        return DeadlineController(reply.Reader(reference, frame, commands, roots, labels, layout=layout))
    return BASE_RESTORE(reference, horizon, rules, evidence=evidence)


def nominate(trials, reference, capability, seed, passive, stats):
    if passive is None or trials.available() < reply.SURVEY+3*reply.OMISSIONS+FIT+SCREEN+RESERVE:
        return ()
    spec, evidence = reply.acquire(trials, reference, capability, passive)
    stats['immediate_alphabet'] += int(evidence.get('immediate_alphabet', False))
    stats['separated_alphabet'] += int(evidence.get('separated_alphabet', False))
    if spec is None:
        return ()
    stats['acquisitions'] += 1
    for _, covered, options in reply.fitting_data(trials, reference, spec, seed, (FIT,)):
        fields, policy = options[reply.binding.SELECTED]
        frame, commands, roots, labels, _ = spec
        start, request, neutral = frame
        state = ((start, request, tuple(sorted(neutral))), commands, roots, labels, (fields, tuple(map(int, policy))))
        rules = (((TAG, True, state), ()),)
        actor = restore(reference, trials.span-1, rules, evidence=True)
        checked = trials.gather(actor, SCREEN, 'separated_contextual_reply_screen')
        stats['complete_fit_receipts'] += covered
        if len(checked) == SCREEN and mean(value for _, value in checked) - trials.floor >= .1*(1.-trials.floor):
            stats['nominations'] += 1
            return rules
    return ()


def reconsider(trials, reference, capability, seed, archive, *, captured, stats, **options):
    owned = bool(archive and archive[0][0][0][0] == TAG)
    if archive and not owned:
        return BASE_COLLECT(trials, reference, capability, seed, archive, **options)
    start = trials.world.spent
    try:
        if owned:
            rules, gain = archive
            if trials.available() >= ARCHIVE+RESERVE:
                actor = restore(reference, trials.span-1, rules, evidence=True)
                refreshed = trials.gather(actor, ARCHIVE, 'separated_reply_archive_check')
                if len(refreshed) == ARCHIVE and mean(value for _, value in refreshed) - trials.floor >= .8*gain:
                    stats['archive_rechecks'] += 1
                    return rules, 'policy_rechecked'
            if not trials.clean:
                return (), 'unverified_separated_reply_archive'
        passive = captured.get(trials, {}).get('baseline')
        if passive is None and owned and trials.available() >= reply.PASSIVE+reply.SURVEY+3*reply.OMISSIONS+FIT+SCREEN+RESERVE:
            passive = reply.prior.probe.gather(trials, reference, reply.PASSIVE, 'separated_reply_archive_preview')
        rules = nominate(trials, reference, capability, seed, passive, stats)
        if rules or not trials.clean:
            return rules, 'separated_reply_candidate' if rules else 'unverified_separated_reply'
    finally:
        stats['charge'] += trials.world.spent - start
    return BASE_COLLECT(trials, reference, capability, seed, None, **options)


def fallback(trials, reference, capability, seed, archive, *, captured, pattern_stats, stats, **options):
    next_route = partial(reconsider, captured=captured, stats=stats)
    with patch.object(baseline, 'BASE_COLLECT', next_route):
        return BASE_FALLBACK(trials, reference, capability, seed, archive,
                             captured=captured, pattern_stats=pattern_stats, **options)


def run(design, identity, arm):
    stats = dict(immediate_alphabet=0, separated_alphabet=0, acquisitions=0, nominations=0,
                 complete_fit_receipts=0, archive_rechecks=0, charge=0)
    with patch.object(baseline.patterns, 'FIT', 48):
        if arm == REFERENCE:
            result = baseline.run_case(design, identity, baseline.ARMS[1], NAMESPACE)
        else:
            with (patch.multiple(baseline, BASE_RESTORE=restore, fallback=partial(fallback, stats=stats)),
                  patch.object(baseline.prior, 'DECLARED_ROUTES', (*baseline.prior.DECLARED_ROUTES, TAG))):
                result = baseline.run_case(design, identity, baseline.ARMS[1], NAMESPACE)
    trace, = result['arms'].values()
    if not trace.get('refused'):
        trace['separated_contextual_replies'] = stats
    return result


def compare(identity):
    family, law, draw = identity
    design = reply.PANELS[family]
    rows, shared = [], None
    for arm in ARMS:
        header = run(design, identity, arm)
        trace, = header.pop('arms').values()
        if shared is not None and header != shared:
            raise ValueError('compare attributed replies on the same world and edit clocks')
        shared = header
        checks = [trial for trial in trace['trials'] if trial['approval'] and trial['route'] == TAG]
        late = routes.active_route(dict(header, arms={arm: trace}), arm, 'final')
        repair = [trial['finish'] - header['switch'] for trial in checks if trial['start'] >= header['switch']]
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, **trace['separated_contextual_replies'],
                         early_gain=trace['scores']['early']['gain'], final_gain=trace['scores']['final']['gain'],
                         final_active=trace['scores']['final']['active'], final_reply=late == TAG,
                         cumulative_gain=trace['cumulative_gain'], approved=len(checks),
                         repaired_delay=min(repair, default=None), exposed=trace['exposed'],
                         raw_loss=trace['any_raw_loss'], paid_loss=trace['paid_loss'], scope_failure=trace['scope_failure']))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=8)
    cli.add_argument('--families', nargs='+', default=reply.FAMILIES)
    cli.add_argument('--laws', nargs='+', default=(*reply.prior.LAWS, 'aliased', 'misdirected'))
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cases = product(args.families, args.laws, range(args.first_draw,args.first_draw+args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
