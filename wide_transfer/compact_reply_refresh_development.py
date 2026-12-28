"""Isolate the cost of relearning sensing and payoff binding after a decoder changes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import sequential_reply_recheck_development as prior


replies, pure = prior.replies, prior.pure
BASE_COLLECT = replies.collect
ARMS = 'sequential_refresh', 'short_survey', 'short_binding', 'short_survey_and_binding'
NAMESPACE = 'disclosed-compact-exclusive-reply-refresh'
SURVEY, BINDING = 8, 1


def collect(trials, reference, cap, seed, archive, *, arm, stats, **options):
    if archive is None or archive[0][0][0][0] != replies.TAG:
        return BASE_COLLECT(trials, reference, cap, seed, archive, **options)
    begin = len(trials.receipts)
    survey = SURVEY if arm in (ARMS[1], ARMS[3]) else pure.SURVEY
    binding = BINDING if arm in (ARMS[2], ARMS[3]) else pure.SCREEN
    with patch.multiple(pure, SURVEY=survey, SCREEN=binding):
        rules, status = BASE_COLLECT(trials, reference, cap, seed, archive, **options)
    new = trials.receipts[begin:]
    stats['fresh_nominations'] += int(status == 'exclusive_reply_fresh')
    stats['survey_resets'] += sum(stage == 'exclusive_live_sensing' for stage, _, _, _ in new)
    stats['binding_screen_resets'] += sum(stage == 'exclusive_live_binding_screen' for stage, _, _, _ in new)
    return rules, status


def evaluate(identity, arm):
    family, law, draw = identity
    stats = dict(attempts=0, contradictions=0, empty_frame_stops=0, recheck_charge=0,
                 fresh_nominations=0, survey_resets=0, binding_screen_resets=0)
    recheck = partial(prior.sequential, stop_without_frame=True, stats=stats)
    acquire = partial(collect, arm=arm, stats=stats)
    with patch.multiple(replies, still_supported=recheck, collect=acquire):
        result = prior.portfolio.evaluate(prior.PANEL[family], identity, prior.portfolio.PRIMARY, NAMESPACE)
    trace, = result['arms'].values()
    repair = [attempt for attempt in trace['trials'] if attempt['approval'] and attempt['route'] == replies.TAG
              and attempt['start'] >= result['switch']]
    first = min(repair, key=lambda attempt: attempt['finish'], default=None)
    return dict(family=family, law=law, draw=draw, arm=arm, **stats,
                early_gain=trace['scores']['early']['gain'], final_gain=trace['scores']['final']['gain'],
                final_active=trace['scores']['final']['active'], cumulative_gain=trace['cumulative_gain'],
                raw_loss=trace['any_raw_loss'], paid_loss=trace['paid_loss'], scope_failure=trace['scope_failure'],
                fit_charge=first['fit_charge'] if first is not None else None,
                audit_charge=first['audit_charge'] if first is not None else None,
                repair_delay=first['finish']-result['switch'] if first is not None else None)


def compare(identity):
    return [evaluate(identity, arm) for arm in ARMS]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=32)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases = product(prior.PANEL, (*pure.LAWS, 'aliased', 'misdirected'), range(args.first_draw, args.first_draw+args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
