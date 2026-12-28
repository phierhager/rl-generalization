"""Keep complete-program search and add checked contextual replies at its fallback."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import commitment_slot_transfer_external as disclosed
from wide_transfer import paired_event_program_service as events
from wide_transfer import public_commitment_slot_service as slot
from wide_transfer import quick_contextual_reply_repair_development as quick
from wide_transfer import reply_pattern_live_development as baseline
from wide_transfer import separated_contextual_replies_service as contextual


REFERENCE, FRESH, ARCHIVE = ARMS = 'complete_program_portfolio', 'contextual_reply_fallback', 'archive_contextual_reply_fallback'
NAMESPACE = 'disclosed-complete-program-and-contextual-replies'
BASE_FALLBACK, BASE_RESTORE = baseline.fallback, baseline.BASE_RESTORE
PANELS = {**{f: slot.preceding for f in slot.preceding.TASKS}, **{f: slot.latest for f in slot.latest.TASKS},
          **{f: disclosed for f in disclosed.TASKS}, **contextual.reply.PANELS}


def restore(reference, horizon, rules, *, evidence=False):
    tag = rules[0][0][0]
    if tag == slot.TAG:
        return slot.restore(reference, horizon, rules, evidence=evidence)
    if tag == contextual.TAG:
        return contextual.restore(reference, horizon, rules, evidence=evidence)
    if tag == events.TAG:
        return events.restore(reference, rules)
    return BASE_RESTORE(reference, horizon, rules, evidence=evidence)


def fallback(trials, reference, cap, seed, archive, *, captured, pattern_stats, slot_stats, event_stats, contextual_stats, rebind, **options):
    next_route = quick.reconsider if rebind else contextual.reconsider
    next_route = partial(next_route, captured=captured, stats=contextual_stats)
    variable = partial(events.reconsider, next_route, captured=captured, stats=event_stats)
    schedules = partial(slot.reconsider, captured=captured, reset_count=slot.FIT[slot.FULL], stats=slot_stats)
    with patch.object(slot, 'BASE_COLLECT', variable), patch.object(baseline, 'BASE_COLLECT', schedules):
        return BASE_FALLBACK(trials, reference, cap, seed, archive,
                             captured=captured, pattern_stats=pattern_stats, **options)


def run(design, identity, arm, namespace=NAMESPACE):
    contextual_stats = dict(immediate_alphabet=0, separated_alphabet=0, acquisitions=0, nominations=0,
                           complete_fit_receipts=0, archive_rechecks=0, charge=0)
    event_stats = dict(paired_timing=0, paired_assignments=0, paired_nominations=0, paired_rechecks=0, paired_event_charge=0)
    if arm == REFERENCE:
        result = slot.run(design, identity, slot.FULL, namespace)
    else:
        slot_stats = dict(timing_supported=0, clock_declines=0, randomized_resets=0, complete_assignments=0,
                          nominations=0, archive_attempts=0, archive_rechecks=0, route_charge=0)
        alternate = partial(fallback, slot_stats=slot_stats, event_stats=event_stats, contextual_stats=contextual_stats,
                            rebind=arm == ARCHIVE)
        new_routes = (*baseline.prior.DECLARED_ROUTES, slot.TAG, events.TAG, contextual.TAG)
        with (patch.multiple(baseline, BASE_RESTORE=restore, fallback=alternate),
              patch.object(baseline.patterns, 'FIT', 48), patch.object(baseline.prior, 'DECLARED_ROUTES', new_routes)):
            result = baseline.run_case(design, identity, baseline.ARMS[1], namespace)
        trace, = result['arms'].values()
        if not trace.get('refused'):
            trace['complete_slot_replay'] = slot_stats
    trace, = result['arms'].values()
    if not trace.get('refused'):
        trace['separated_contextual_replies'] = contextual_stats
        trace['paired_event_programs'] = event_stats
    return result


def compare(identity):
    family, law, draw = identity
    design = PANELS[family]
    rows, shared, previous_trace = [], None, None
    for arm in ARMS:
        observed = run(design, identity, arm)
        trace, = observed.pop('arms').values()
        if shared is None:
            shared, previous_trace = observed, trace
        elif shared != observed:
            raise ValueError('compare the two added reply routes on the same world and clocks')
        if trace.get('refused'):
            rows.append(dict(family=family, law=law, draw=draw, arm=arm, refused=True, spent=trace['spent']))
            continue
        routes = ('separated_contextual_replies', 'paired_event_programs')
        old = {key: value for key, value in previous_trace.items() if key not in routes}
        same = old == {key: value for key, value in trace.items() if key not in routes}
        previous_steps = trace['complete_slot_replay']
        replies = trace['separated_contextual_replies']
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, refused=False, same=same,
                         early=trace['scores']['early']['gain'], final=trace['scores']['final']['gain'],
                         cumulative=trace['cumulative_gain'], final_active=trace['scores']['final']['active'],
                         slot_nominations=previous_steps['nominations'], contextual_nominations=replies['nominations'],
                         paired_event_nominations=trace['paired_event_programs']['paired_nominations'],
                         rebounds=replies.get('rebound_nominations',0), paid=trace['paid_loss'],
                         raw=trace['any_raw_loss'], scope=trace['scope_failure']))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=4)
    cli.add_argument('--families', nargs='+', default=(*slot.latest.NOMINATIONS, slot.latest.REFUSAL))
    cli.add_argument('--laws', nargs='+', default=(*slot.preceding.witnesses.LAWS, 'unspecified', 'misdeclared'))
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cases = ((fam, law, draw) for fam, law, draw in product(args.families,args.laws,range(args.first_draw,args.first_draw+args.draws))
             if law in PANELS[fam].regimes(fam))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare,cases) for row in group])
