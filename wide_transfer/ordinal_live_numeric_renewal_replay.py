"""Replay decline tests on exact authenticated renewal returns of disclosed numeric policies."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import read_csv, write_csv
from wide_transfer import live_ordinary_readout_credit_development as learner
from wide_transfer import ordinal_gain_change_development as monitor
from wide_transfer.command_readout_evidence_development import CONVEYOR, FERMENTER, TRAP
from wide_transfer.live_recipe_excitation_external_tasks import BUOYANCY


ROSTER = {(CONVEYOR, 'stationary'), (CONVEYOR, 'dynamics'), (TRAP, 'stationary'), (TRAP, 'dynamics'),
          (FERMENTER, 'stationary'), (FERMENTER, 'observation'), (BUOYANCY, 'objective')}
RECEIPTS = Path(__file__).with_name('live-ordinary-readout-credit-development.csv')
SPACING = learner.live.boundary.spacing
LIVE_PAIRS = 288


def compare(case):
    name, identity, expected = case
    family, law, draw = identity
    panel = import_module(name)
    original, offered = SPACING.monitor, []

    def capture(batch):
        factory = original(batch)

        def make(frame, roles):
            class Renewal(factory(frame, roles)):
                def pair_wrapper(self, pair):
                    inherited = super().pair_wrapper(pair)

                    def record(native, checked, reference, policy, mode, order, score, floor):
                        start = checked.spent
                        result = inherited(native, checked, reference, policy, mode, order, score, floor)
                        _, candidate, baseline, _, receipts = result
                        if (isinstance(getattr(policy, 'base', None), learner.Policy) and baseline is not None
                                and len(receipts) == 2 and all(valid for _, valid in receipts)
                                and mode == self.capability.catalogue.ordinary):
                            offered.append((start, checked.spent, candidate - baseline))
                        return result

                    return record

            return Renewal

        return make

    with patch.object(SPACING, 'monitor', capture):
        header, trace = learner.collect(panel, identity, learner.FACTORED, learner.NAMESPACE)
    receipt = learner.service.trace_receipts(dict(header, arms={learner.FACTORED: trace}))[0]
    if receipt['trace_sha256'] != expected:
        raise ValueError('the renewal instrumentation must reproduce the unchanged live trace')
    fits = {event['start'] for event in trace['binding_events'] if event.get('numeric_nomination')}
    admitted = min((trial['finish'] for trial in trace['trials'] if trial['approval'] and trial['start'] in fits
                    and trial['finish'] < header['switch']), default=None)
    if admitted is None:
        return []
    change, early = header['switch'], header['clocks']['early']
    withdrawn, reason = min(((clock, reason) for clock, reason in trace['alarms'] if clock >= admitted),
                            default=(None, None))
    halt = trace['spent'] if withdrawn is None else withdrawn
    floor, ceiling = panel.FAMILIES[family].baseline, panel.ceiling(family, law)
    pairs = [(start, end, value / (ceiling - floor)) for start, end, value in offered if admitted <= start <= end <= halt]
    pre = [gain for _, end, gain in pairs if end < change]
    post = [gain for start, _, gain in pairs if start >= change]
    seed = f'engineering-numeric-ordinal-renewal:{family}:{draw}'
    watched = pairs[:LIVE_PAIRS]
    margin = monitor.MARGIN * (1. - floor) / (ceiling - floor)
    timestamps = monitor.alarms((gain for _, _, gain in watched), seed, horizon=LIVE_PAIRS, margin=margin)
    common = dict(family=family, law=law, draw=draw, change=change, early_clock=early, admitted=admitted,
                  original_alarm=withdrawn, original_reason=reason, technical_pairs=len(pairs), watched_pairs=len(watched), pre_pairs=len(pre),
                  post_pairs=len(post), mean_pre=mean(pre) if pre else None, mean_post=mean(post) if post else None,
                  trace_sha256=expected)
    records = []
    for arm, raised in zip(monitor.ARMS, timestamps, strict=True):
        at = pairs[raised - 1][1] if raised is not None else None
        records.append(dict(common, arm=arm, detection=at, early_detected=at is not None and change <= at <= early,
                            pre_alarm=at is not None and at < change))
    return records


def cases():
    receipts = {(row['family'], row['law'], int(row['draw'])): row['trace_sha256'] for row in read_csv(RECEIPTS)
                if row['arm'] == learner.FACTORED and (row['family'], row['law']) in ROSTER}
    return [(name, identity, receipts[identity]) for name, identity in learner.engineering() if identity in receipts]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for result in pool.map(compare, cases()) for row in result])
