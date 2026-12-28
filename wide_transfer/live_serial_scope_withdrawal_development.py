"""Compare passive and active serial support checks on matched live worlds."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import live_budgeted_serial_evidence_development as previous
from wide_transfer import observed_serial_scope_timing as structural
from wide_transfer.verified_native_routing_support import signature


NAMESPACE = 'disclosed-live-serial-scope-withdrawal'
RESERVED, DRAWS = 2329099, range(2329100, 2329108)
PASSIVE, ACTIVE = ARMS = 'existing_return_watch', 'checked_serial_frame_watch'
CASES = (*previous.CASES, *((family, law) for family in (previous.evidence.FREQUENCY, previous.evidence.CORRELATION)
                            for law in ('dynamics', 'objective', 'actions')))


def measure(identity):
    (family, law), draw = identity
    shared, results = None, []
    for arm in ARMS:
        samples = []
        monitor = structural.watch(previous.live.monitor, samples, withdraw=arm == ACTIVE)
        with patch.object(previous.live, 'monitor', monitor), patch.object(previous, 'NAMESPACE', NAMESPACE):
            header, trace = previous.collect((family, law, draw), previous.BUDGETED)
        if shared is not None and shared != header:
            raise ValueError('the structural monitor comparison must share the concealed edit and clocks')
        shared = header
        row = dict(family=family, law=law, draw=draw, arm=arm, refused=bool(trace.get('refused')),
                   spent=trace['spent'], signature=signature(trace))
        if not row['refused']:
            change = header['switch']
            first = min((point for point, _ in trace['alarms'] if point >= change), default=None)
            invalidations = [point for point, cause in trace['alarms'] if cause == structural.ALARM]
            admitted = [trial for trial in trace['trials'] if trial['start'] >= change and trial['approval']]
            early = header['clocks']['early']
            row.update(**{key: score['gain'] for key, score in trace['scores'].items()},
                       cumulative=trace['cumulative_gain'], complete_checks=len(samples),
                       observed_contradictions=sum(count > 0 for _, count in samples),
                       serial_alarms=len(invalidations), false_serial_alarm=any(time < change for time in invalidations),
                       first_alarm=None if first is None else first - change, fresh=len(admitted),
                       fresh_by_early=sum(trial['finish'] <= early for trial in admitted),
                       active=trace['scores']['final']['active'], raw=trace['any_raw_loss'], paid=trace['paid_loss'],
                       scope=trace['scope_failure'], assessment_loss=any(score['raw_loss'] for score in trace['scores'].values()))
        results.append(row)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    identities = product(CASES, (RESERVED,) if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(measure, identities) for row in group])
