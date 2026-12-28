"""Extend an initially short structural refresh only when its evidence is incomplete."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import compact_reply_refresh_development as compact


prior, replies, pure = compact.prior, compact.replies, compact.pure
BASE_COLLECT = compact.BASE_COLLECT
ARMS = 'sequential_refresh', 'short_binding', 'adaptive_survey_and_short_binding'
NAMESPACE = 'disclosed-adaptive-exclusive-reply-refresh'
FIRST, LAST = 8, 16


def fit_frame(trials, reference, cap, baseline, *, stats):
    frame = pure.cadence.boundaries(baseline[0]) if baseline is not None else None
    if frame is None:
        return None
    commands = tuple(sorted(set(cap.allowed_commands) - set(baseline[1].ravel()) - {reference.fallback}))
    reserve = replies.live.service.learner.prior.boundary.RANDOM + 12
    binding = 6*compact.BINDING + pure.CHECK + reserve
    if len(commands) != 3 or trials.available() < FIRST + binding:
        return None

    reader = pure.Reader(reference, frame, commands)
    groups = []
    for target in (FIRST, LAST):
        needed = target-len(groups)
        if trials.available() < needed + binding:
            return None
        observed = pure.probe.gather(trials, reader, needed, 'exclusive_live_sensing')
        if observed is None:
            return None
        groups.extend(pure.windows(observed, frame, commands))
        polarity, _, _ = pure.fit_polarity(groups, commands)
        if polarity:
            stats['first_survey_supported' if target == FIRST else 'extended_survey_supported'] += 1
            symbols = tuple(tuple(sorted({word for episode in groups for window in episode for word in window[command]}))
                            for command in commands)
            start, request, passive = frame
            return (start, request, tuple(sorted(passive))), commands, polarity, symbols, ()
    return None


def collect(trials, reference, cap, seed, archive, *, arm, stats, **options):
    if arm != ARMS[-1]:
        return compact.collect(trials, reference, cap, seed, archive, arm=arm, stats=stats, **options)
    if archive is None or archive[0][0][0][0] != replies.TAG:
        return BASE_COLLECT(trials, reference, cap, seed, archive, **options)
    begin = len(trials.receipts)
    with (patch.object(replies, 'fit_frame', partial(fit_frame, stats=stats)),
          patch.object(pure, 'SCREEN', compact.BINDING)):
        rules, status = BASE_COLLECT(trials, reference, cap, seed, archive, **options)
    new = trials.receipts[begin:]
    stats['fresh_nominations'] += int(status == 'exclusive_reply_fresh')
    stats['survey_resets'] += sum(stage == 'exclusive_live_sensing' for stage, _, _, _ in new)
    stats['binding_screen_resets'] += sum(stage == 'exclusive_live_binding_screen' for stage, _, _, _ in new)
    return rules, status


def evaluate(panel, identity, arm, namespace=NAMESPACE):
    stats = dict(attempts=0, contradictions=0, empty_frame_stops=0, recheck_charge=0,
                 fresh_nominations=0, survey_resets=0, binding_screen_resets=0,
                 first_survey_supported=0, extended_survey_supported=0)
    recheck = partial(prior.sequential, stop_without_frame=True, stats=stats)
    acquire = partial(collect, arm=arm, stats=stats)
    with patch.multiple(replies, still_supported=recheck, collect=acquire):
        result = prior.portfolio.evaluate(panel, identity, prior.portfolio.PRIMARY, namespace)
    trace, = result['arms'].values()
    if not trace.get('refused'):
        trace['adaptive_reply_refresh'] = stats
    return result


def compare(identity):
    family, law, draw = identity
    rows = []
    for arm in ARMS:
        result = evaluate(prior.PANEL[family], identity, arm)
        trace, = result['arms'].values()
        repairs = [attempt for attempt in trace['trials'] if attempt['approval'] and attempt['route'] == replies.TAG
                   and attempt['start'] >= result['switch']]
        first = min(repairs, key=lambda attempt: attempt['finish'], default=None)
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, **trace['adaptive_reply_refresh'],
                         early_gain=trace['scores']['early']['gain'], final_gain=trace['scores']['final']['gain'],
                         final_active=trace['scores']['final']['active'], cumulative_gain=trace['cumulative_gain'],
                         raw_loss=trace['any_raw_loss'], paid_loss=trace['paid_loss'], scope_failure=trace['scope_failure'],
                         fit_charge=first['fit_charge'] if first is not None else None,
                         repair_delay=first['finish']-result['switch'] if first is not None else None))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=16)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases = product(prior.PANEL, (*pure.LAWS, 'aliased', 'misdirected'), range(args.first_draw, args.first_draw+args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
