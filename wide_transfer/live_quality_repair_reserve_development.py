"""Test quality upgrades with a protected repair admission held in reserve."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import live_role_quality_challenger_development as live
from wide_transfer import recurrent_failure_budget_development as service


NAMESPACE = 'disclosed-quality-with-repair-reserve'
RESERVED, DRAWS = 2327299, range(2327300, 2327308)
BASE, LEGACY, REACTIVE, QUALITY, LEARNED = ARMS = ('two_admissions', 'original_supplied_quality', 'three_admissions',
                                                 'reserved_supplied_quality', 'reserved_learned_quality')
LEASE_ALLOWANCES = (.05 / 3,) * 3
RECOVERY_WINDOW = 100
ORIGINAL_RUN = service.run


class Allowance:
    def __init__(self):
        self.used = 0
        self.configured = False

    def permits_voluntary(self):
        return self.configured and self.used + 1 < len(LEASE_ALLOWANCES)

    def run(self, *args, limits, after_loss, build, **kwargs):
        if after_loss or self.configured or tuple(limits) != (.025, .025):
            raise ValueError('this comparison requires the existing two-admission risk ledger')
        self.configured = True

        def build_with_meter(*arguments, **options):
            self.used += 1
            return build(*arguments, **options)

        return ORIGINAL_RUN(*args, limits=LEASE_ALLOWANCES, after_loss=after_loss, build=build_with_meter, **kwargs)


def collect(identity, arm):
    with patch.object(live, 'NAMESPACE', NAMESPACE):
        if arm == BASE:
            return live.collect(identity, live.REACTIVE)
        if arm == LEGACY:
            return live.collect(identity, live.SUPPLIED)
        allowance = Allowance()
        policy = {REACTIVE: live.REACTIVE, QUALITY: live.SUPPLIED, LEARNED: live.LEARNED}[arm]
        with patch.object(service, 'run', allowance.run):
            header, trace = live.collect(identity, policy, challenger_guard=allowance.permits_voluntary,
                                         repair_reserve=RECOVERY_WINDOW)
        if not trace.get('refused') and (not allowance.configured or allowance.used != len(trace['trials'])):
            raise ValueError('the service must use exactly the registered admission meter')
        return header, trace


def evaluate(identity):
    shared, rows = None, []
    family, law, draw = identity
    for arm in ARMS:
        header, trace = collect(identity, arm)
        if shared is not None and shared != header:
            raise ValueError('admission-reserve arms require identical hidden edits and assessment clocks')
        shared = header
        row = dict(family=family, law=law, draw=draw, arm=arm, refused=bool(trace.get('refused')), spent=trace['spent'])
        if not row['refused']:
            probes = trace.get('quality_challengers', ())
            handoffs = {probe['handoff']: probe for probe in probes if 'handoff' in probe}
            selected = sum(probe['stage'] == 'selected' for probe in probes)
            accepted = [trial for trial in trace['trials'] if trial['approval'] and trial['start'] in handoffs]
            if any(not trial['repair_challenges'] for trial in accepted):
                raise ValueError('confirmed voluntary approvals retain independent pressure testing')
            late = [trial for trial in trace['trials'] if trial['start'] >= header['switch'] and trial['approval']
                    and trial['repair_challenges']]
            row.update(**{phase: score['gain'] for phase, score in trace['scores'].items()},
                       cumulative=trace['cumulative_gain'], active=trace['scores']['final']['active'],
                       probes=len(probes), attempts=len(trace['trials']), selected=selected, handoffs=len(handoffs),
                       voluntary_approved=len(accepted), late_approved=len(late), fresh_voluntary=sum(
                           handoffs[trial['start']]['start'] >= header['switch'] for trial in accepted),
                       charged=sum(receipt[2] for probe in probes for receipt in probe['source']),
                       exposed=trace['exposed'], raw=trace['any_raw_loss'], paid=trace['paid_loss'],
                       scope=trace['scope_failure'], assessment_loss=any(score['raw_loss'] for score in trace['scores'].values()))
        rows.append(row)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    roster = ((family, law, draw) for (family, law), draw in product(live.CASES, (RESERVED,) if args.smoke else DRAWS))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for rows in pool.map(evaluate, roster) for row in rows])
