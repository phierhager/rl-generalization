"""Retire stale numeric leases on independent public-transition evidence."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import decision_transition_monitor_development as diagnostic
from wide_transfer import live_ordinary_readout_credit_development as learner


CONTROL, PRIMARY = ARMS = learner.FACTORED, 'live_numeric_transition_response'
NAMESPACE = 'engineering-live-numeric-transition-response'
DRAWS = range(2306270, 2306286)
CAUSE = 'numeric_public_transition_changed'
spacing = learner.live.boundary.spacing
BASE_MONITOR = spacing.monitor


def monitor(batch, recorded, resolve=None, schedule=None):
    parent = BASE_MONITOR(batch)

    def factory(frame, roles):
        class Renewal(parent(frame, roles)):
            def pair_wrapper(self, pair):
                inherited = super().pair_wrapper(pair)

                def observe(native, checked, reference, policy, mode, order, score, floor):
                    result = inherited(native, checked, reference, policy, mode, order, score, floor)
                    self.transition_alarm = False
                    actor = getattr(policy, 'base', None)
                    numeric = isinstance(actor, learner.Policy)
                    if self.numerical_policy is not policy:
                        self.numerical_policy = policy
                        self.transition_forecast = diagnostic.Forecast(actor) if numeric and schedule is None else None
                    trial, value, baseline, _, receipts = result
                    if (numeric and trial is not None and baseline is not None and value >= floor
                            and len(receipts) == 2 and all(valid for _, valid in receipts)
                            and mode == self.capability.catalogue.ordinary):
                        if schedule is not None:
                            self.transition_alarm = checked.spent >= self.transition_review_clock
                        elif self.transition_watch.process.alarm is None:
                            path = self.transition_forecast.episode(trial)
                            if path is not None and (scores := self.transition_forecast.update(path)) is not None:
                                self.transition_alarm = self.transition_watch.observe(scores[0])
                    return result

                return observe

            def watch_type(self, watch):
                parent_watch, renewal = super().watch_type(watch), self

                class Watch(parent_watch):
                    def __init__(self, *args, **kwargs):
                        super().__init__(*args, **kwargs)
                        renewal.numerical_policy = None
                        self.transition_handled = False
                        if schedule is None:
                            renewal.transition_watch = diagnostic.ordinal.OrdinalWatch(
                                f'{renewal.seed}:numeric-public-transition:{renewal.leases}', diagnostic.ALPHA)
                        else:
                            renewal.transition_review_clock = schedule(renewal)

                    def alarm(self, candidate, baseline):
                        cause = super().alarm(candidate, baseline)
                        if cause is None and renewal.transition_alarm and not self.transition_handled:
                            self.transition_handled = True
                            recorded.append(renewal.world.spent)
                            return resolve(renewal) if resolve is not None else CAUSE
                        return cause

                return Watch

        return Renewal

    return factory


def paired(panel, identity, namespace=NAMESPACE):
    header, control = learner.collect(panel, identity, learner.FACTORED, namespace)
    clocks = []
    with patch.object(spacing, 'monitor', partial(monitor, recorded=clocks)):
        matched, primary = learner.collect(panel, identity, learner.FACTORED, namespace)
    if header != matched:
        raise ValueError('both services must retain matching edit, early and late assessment clocks')
    if not primary.get('refused'):
        if clocks != [time for time, reason in primary['alarms'] if reason == CAUSE]:
            raise ValueError('each early withdrawal must be linked to its authenticated numeric lease')
        primary['numeric_transition_alarms'] = tuple(clocks)
    return dict(header, arms={CONTROL: control, PRIMARY: primary})


def evaluate(identity):
    panel = diagnostic.disclosed.disclosed
    event = paired(panel, identity)
    records = learner.service.trace_receipts(event)
    for item in records:
        trace = event['arms'][item['arm']]
        if item['refused']:
            continue
        alarms = trace.get('numeric_transition_alarms', ())
        switch = event['switch']
        repairs = [trial for trial in trace['trials']
                   if trial['start'] in alarms and trial['approval'] and trial['repair_challenges']]
        post = [trial for trial in repairs if trial['start'] >= switch]
        item.update(transition_alarms=len(alarms), alarms_preedit=sum(at < switch for at in alarms),
                    alarms_early=sum(switch <= at <= event['clocks']['early'] for at in alarms),
                    fresh_repair=len(post), early_repair=sum(trial['finish'] <= event['clocks']['early'] for trial in post),
                    cumulative=trace['cumulative_gain'], exposed=trace['exposed'],
                    sequence_checks=len(trace['sequence_renewals']))
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    panel = diagnostic.disclosed.disclosed
    conditions = tuple(product(diagnostic.FAMILIES, diagnostic.LAWS))
    conditions += tuple(product((panel.REFUSAL,), ('aliased', 'misdirected')))
    roster = ((family, law, draw) for (family, law), draw in product(conditions, DRAWS[:1] if args.smoke else DRAWS))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for records in pool.map(evaluate, roster) for row in records])
