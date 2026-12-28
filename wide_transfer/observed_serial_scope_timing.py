"""Replay the first complete public contradictions of an admitted serial layout."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from csv import DictReader
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import live_directed_serial_evidence_development as service
from wide_transfer.verified_native_routing_support import signature


ALARM = 'checked_serial_frame_invalid'


def serial_actor(policy):
    while isinstance(policy, service.live.core.DeadlineController):
        policy = policy.base
    return policy if isinstance(policy, service.serial_service.Candidate) else None


def complete_scope(trial, layout):
    words, actions, _ = service.live.core.histories(((trial, 0.),))[0]
    tape = tuple(map(service.serial.unwrap, words[:len(actions)]))
    episodes = service.serial.batches(((tape, actions, 0.),), layout.reset)
    return bool(episodes and all(service.serial.allowed_lot(ordered, layout) for lots, _ in episodes
                                 for ordered, _ in lots))


def watch(original, samples, *, withdraw):
    def monitor(batch, method):
        base = original(batch, method)

        def factory(frame, roles):
            class Renewal(base(frame, roles)):
                count = 0
                previous = None

                def pair_wrapper(self, pair):
                    protected = super().pair_wrapper(pair)

                    def capture(native, checked, reference, candidate, mode, order, score, floor):
                        self.serial_alarm = False
                        result = protected(native, checked, reference, candidate, mode, order, score, floor)
                        trial, value, baseline, _, tickets = result
                        actor = serial_actor(candidate)
                        if (actor is None or trial is None or baseline is None or value < floor
                                or mode != self.capability.catalogue.ordinary or not all(valid for _, valid in tickets)
                                or len(trial.trace) < checked.interface.horizon - 1 or not trial.trace[-1][2].done):
                            return result
                        if candidate is not self.previous:
                            self.previous, self.count = candidate, 0
                        supported = complete_scope(trial, actor.readout)
                        self.count = 0 if supported else self.count + 1
                        self.serial_alarm = self.count >= 2
                        samples.append((native.spent, self.count))
                        return result

                    return capture

                def watch_type(self, base_watch):
                    parent, renewal = super().watch_type(base_watch), self

                    class Watch(parent):
                        def alarm(self, candidate, baseline):
                            cause = super().alarm(candidate, baseline)
                            return ALARM if withdraw and cause is None and getattr(renewal, 'serial_alarm', False) else cause

                    return Watch

            return Renewal

        return factory

    return monitor


def observe(source):
    identity = source['family'], source['law'], int(source['draw'])
    samples = []
    with patch.object(service.live, 'monitor', watch(service.live.monitor, samples, withdraw=False)):
        header, trace = service.collect(identity, service.DIRECTED)
    if signature(trace) != source['trace']:
        raise ValueError('the structural monitor tap must reproduce the untapped operating history')
    family, law, draw = identity
    switch, early = header['switch'], header['clocks']['early']
    first = min((time for time, count in samples if count >= 2 and time >= switch), default=None)
    observed = min((time for time, _ in trace['alarms'] if time >= switch), default=None)
    return dict(family=family, law=law, draw=draw, checks=len(samples), early_checks=sum(
        switch <= time <= early for time, _ in samples), unsupported=sum(count > 0 for _, count in samples),
        preedit_scope_alarm=any(count >= 2 for time, count in samples if time < switch),
        scope_alarm_delay=first - switch if first is not None else None,
        recorded_alarm_delay=observed - switch if observed is not None else None, exact=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    families = service.evidence.FREQUENCY, service.evidence.CORRELATION
    with args.source.open(encoding='utf-8', newline='') as file:
        selected = [row for row in DictReader(file) if row['family'] in families and row['arm'] == service.DIRECTED
                    and row['law'] in ('stationary', 'observation', 'aliased', 'misdirected')]
    if len(selected) != 8 * len(service.DRAWS):
        raise ValueError('require the complete paired serial monitoring cohort')
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, list(pool.map(observe, selected)))
